# Kernel design and tuning

[Forward kernel](../csrc/fwd_kernel.cuh) · [Backward kernels](../csrc/bwd_kernel.cuh) · [PTX helpers](../csrc/mma_helpers.cuh)

All matrix products use FP16 Tensor Core inputs and FP32 accumulators. The head dimension is a compile-time specialization. Full tiles use unguarded copies. Partial tiles use zero-filled asynchronous copies, explicit masks and guarded stores.

## Forward

Four warps own 64 query rows. They load Q into registers and reuse the same shared memory for a K tile and a V tile. V loads overlap the score product. Once K is free, the next K load overlaps the probability and output calculations. This keeps one K and one V resident. In the tuning runs on the RTX 3050, holding two of each or moving to 128 query rows usually cost more than they saved.

The kernel reduces the unscaled score maximum before applying the positive scale. Four lanes maintain separate partial softmax denominators. Each partial sum gets the same rescaling factor when the maximum changes, so the lanes only need to add their sums once at the end. Probabilities use base-2 exponentials. The saved log-sum-exp is in natural log units.

For causal inputs, forward and dQ start with the last query block, which has the most visible keys. A block skips key tiles beyond its last visible key. Only warps that cross the diagonal need a causal mask.

## Backward

1. A preprocessing kernel computes the row dot products of O and dO and converts log-sum-exp to base 2.
2. Eight warps own 64 key rows for dK and dV. Each warp computes 16 × 8 query-key scores, transposes packed probabilities and score derivatives with `movmatrix`, and accumulates gradients as feature-by-key tiles. Each block sums contributions from every query head that shares its KV head. Each output tile has one writer.
3. Four warps own 64 query rows for dQ. Q stays in registers. At D ≤ 128, dO also stays in registers, leaving both shared-memory regions available for the K/V pipeline.

The two gradient kernels each recompute scores and probability derivatives. This avoids an N × N workspace and cross-block atomics, but repeats arithmetic. Splitting the output columns across warps also removed register spills in a prototype, at the cost of computing the same scores twice within a block. Splitting the key rows avoids that duplication.

At D ≤ 160, the dK/dV kernel keeps the stationary K and V fragments in registers. Larger heads read them from shared memory to leave room for the FP32 accumulators. The two stages each contain Q, dO and the corresponding row statistics.

## Tile selection

[Forward dispatch](../csrc/fwd_launch.cuh) and [backward dispatch](../csrc/bwd_launch.cuh) set the following widths. A pair in a column gives dense / causal. Memory values are dynamic shared bytes per block.

| D | Forward KV rows | dQ KV rows | dK/dV query rows | Forward bytes | dQ bytes | dK/dV bytes |
|---:|---:|---:|---:|---:|---:|---:|
| 32 | 64 | 32 | 64 | 10,240 | 10,240 | 31,744 |
| 64 | 64 | 16 / 32 | 32 | 18,432 | 18,432 | 37,376 |
| 80 | 64 | 32 | 64 | 22,528 | 22,528 | 68,608 |
| 96 | 32 | 16 | 64 | 13,312 | 26,624 | 80,896 |
| 128 | 64 | 32 | 32 | 34,816 | 34,816 | 70,144 |
| 160 | 32 | 16 | 32 | 21,504 | 43,008 | 86,528 |
| 192 | 32 | 16 | 32 | 25,600 | 51,200 | 98,816 |
| 224 | 32 | 16 | 16 | 29,696 | 59,392 | 89,344 |
| 256 | 32 / 16 | 16 | 16 | 33,792 | 67,584 | 98,560 |

Let `C` be the relevant KV tile width and `R` the dK/dV query tile width. All counts below are in bytes.

- Forward uses `2 × max(64, 2C) × (D + 8)`.
- dQ uses `2 × max(128, 4C + retained) × (D + 8)`, where `retained` is 64 for D > 128 and zero otherwise.
- dK/dV uses `2 × (128 + 4R) × stride + 16R`. The last term covers two FP32 statistics per row for each of two stages.

On sm_86 the [per-block opt-in limit is 99 KiB](https://docs.nvidia.com/cuda/archive/12.5.1/ampere-tuning-guide/index.html#unified-shared-memory-l1-texture-cache). The usual stride is D + 8. With that padding the selected dK/dV configurations for D = 192 and 256 would require 102,912 and 101,632 bytes. Both exceed 101,376 bytes. These two configurations use stride D and XOR the position of each 16-byte chunk with the low three row bits inside each 64-column group. The copy and matrix load must use the same permutation.

## Resource checks

On the tested CUDA 11.8 build, `cuobjdump --dump-resource-usage flash_acc_reg/_C*.so` reported the following per-thread counts for D = 256, full tiles, dK/dV.

| Mask | Original registers | Tuned registers | Original stack bytes | Tuned stack bytes |
|---|---:|---:|---:|---:|
| Dense | 255 | 238 | 248 | 0 |
| Causal | 255 | 244 | 280 | 0 |

Some other specializations still use small stack frames, including dense D = 224 forward and dQ. Shared-memory capacity alone does not predict throughput. The compiler register allocation and the number of active warps also matter.
