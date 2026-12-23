# Attention kernels

[Forward](../csrc/fwd_kernel.cuh) · [Backward](../csrc/bwd_kernel.cuh) · [PTX helpers](../csrc/mma_helpers.cuh) · [Dispatch](../csrc/bwd_launch.cuh)

The CUDA kernels use FP16 Tensor Core inputs and FP32 accumulators. They specialize on head dimension and mask at compile time. Partial tiles use zero-filled asynchronous copies, explicit masks and guarded output stores.

## Forward

Four warps own 64 query rows. They load Q into registers and reuse the same shared memory for K and V. The V load overlaps the score product. The next K load overlaps softmax and the output product. Only one tile of each operand needs to be resident.

The running maximum is in base 2. Four lanes keep partial softmax denominators, applying the same rescaling factor when a row maximum changes. They reduce the partial sums once after the last tile. The kernel writes the normalized output and a natural-log log-sum-exp for each row.

Causal masking uses the bottom-right diagonal. Blocks skip future keys and start with the longest query blocks. A fully masked row has zero output and a log-sum-exp of negative infinity.

## Backward

Each row first computes the dot product of the forward output and its incoming gradient, denoted by Δ. A tile of probabilities P can then be reconstructed using the saved row statistics. For the unscaled score gradient G, the kernel computes

```text
P  = exp(Q Kᵀ / √D − logsumexp)
G  = P ⊙ (dO Vᵀ − Δ)
dV = Pᵀ dO
dK = Gᵀ Q / √D
dQ = G K / √D
```

### Fused path

When both sequence lengths are at least 512, the key length is divisible by 64 and the query length is divisible by the query tile size below, one main kernel computes all three products. PyTorch deterministic mode disables this path.

1. Preprocessing computes Δ, converts the saved statistics to base 2 and clears an FP32 buffer with one element per Q element.
2. Eight warps own 64 keys per block. Each warp computes scores for eight keys at a time. It uses register transposes for dK and dV and writes its columns of G to shared memory. The block synchronizes and multiplies G by K for dQ. The same scores and probability derivatives serve all three gradients.
3. Different key blocks contribute to the same query rows. They add their partial dQ values atomically in FP32, with 32 adjacent words per warp instruction. A final kernel restores the output layout, scales by 1/√D and converts to FP16.

For grouped heads each block visits all query heads sharing its KV head. The block writes dK and dV once. The order of the dQ additions can vary between runs. The FP32 workspace costs `4 × B × H × Sq × D` bytes, in addition to the row statistics.

### Deterministic and partial-tile path

With `torch.use_deterministic_algorithms(True)`, small sequences, or incomplete tiles, dK/dV and dQ use separate kernels. Each gradient tile has a single writer. This path recomputes score and probability-gradient products in the dQ kernel and avoids the atomic workspace.

## Tile and memory budgets

The query rows in the third column determine alignment for the fused path. The fourth column gives the rows used by the separate dK/dV kernel. A pair denotes dense / causal.

| Head dimension | Forward KV rows | Fused query rows | Separate dK/dV query rows | Separate dQ KV rows | Fused shared bytes per block |
|---:|---:|---:|---:|---:|---:|
| 32 | 64 | 64 | 64 | 32 | 40,960 |
| 64 | 64 | 32 | 32 | 16 / 32 | 41,984 |
| 80 | 64 | 64 | 64 | 32 | 77,824 |
| 96 | 32 | 64 | 64 | 16 | 90,112 |
| 128 | 64 | 32 | 32 | 32 | 74,752 |
| 160 | 32 | 32 | 32 | 16 | 91,136 |
| 192 | 32 | 16 | 32 | 16 | 76,288 |
| 224 | 32 | 16 | 16 | 16 | 91,648 |
| 256 | 32 / 16 | 16 | 16 | 16 | 100,864 |

For R query rows, two stages of Q and dO, two stationary 64-row K/V tiles and two FP32 row statistics per stage require `2 × (128 + 4R) × stride + 16R` bytes. The fused kernel adds `2 × R × 72` bytes for G, including eight padding columns.

The stride is D + 8 except at D = 192 and 256. These dimensions use stride D with an XOR permutation of 16-byte chunks within each group of 64 features. The same permutation is applied to asynchronous copies and matrix loads. This keeps the largest specialization below the [99 KiB per-block shared-memory limit on compute capability 8.6](https://docs.nvidia.com/cuda/archive/12.5.1/ampere-tuning-guide/index.html#unified-shared-memory-l1-texture-cache).

Forward uses `2 × max(64, 2C) × (D + 8)` bytes for C key rows. The separate dQ kernel double-buffers K/V and keeps dO in registers at D ≤ 128. Its shared-memory allocation is `2 × max(128, 4C + retained) × (D + 8)`, with 64 retained rows for D > 128 and zero otherwise.
