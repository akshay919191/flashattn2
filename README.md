# FlashAttention in CUDA C++

Fused FP16 attention for PyTorch, implemented in CUDA C++ and inline PTX. The forward and backward kernels use Tensor Cores, FP32 accumulation and tiled softmax. They support dense and causal attention, grouped and multi-query heads, and different query and key lengths.

[Build](#build) · [Use](#use) · [Test](#test) · [Benchmarks](#benchmarks) · [Kernel design and tile sizes](docs/kernels.md)

On an **RTX 3050 6 GB Laptop GPU**, median speedup over the original implementation was **1.048× forward** and **1.032× backward** across 18 configurations per pass. The largest improvement was in backward at head dimension 256, with a **1.266×** median speedup. PyTorch Flash SDPA still led backward.

## Build

The tested setup uses Linux, Conda, Python 3.10, PyTorch 2.7.1+cu118, CUDA Toolkit 11.8 and GCC/G++ 11. You need an NVIDIA GPU with compute capability 8.0 or newer and a toolkit that supports its architecture. Testing and tuning were on sm_86.

```bash
git clone https://github.com/akshay919191/flashattn2.git
cd flashattn2
bash setup_env.sh
conda activate akku
python -m tests.smoke
```

The script creates `akku` from [environment.yml](environment.yml) if needed, then builds the extension in editable mode. An existing `akku` must already have the [Python dependencies](requirements.txt). The script uses the visible GPU's architecture and two build workers by default. It does not install system packages.

<details>
<summary>System prerequisites, custom toolchains and manual builds</summary>

For Ubuntu or Debian with the NVIDIA CUDA package repository configured, the tested toolchain can be installed with

```bash
sudo apt install gcc-11 g++-11 cuda-nvcc-11-8 cuda-libraries-dev-11-8
```

The script defaults to `/usr/local/cuda-11.8`, `gcc-11` and `g++-11`. Set `FLASH_CUDA_HOME`, `FLASH_CC` and `FLASH_CXX` for other paths. The toolkit must match your PyTorch CUDA build. Set `TORCH_CUDA_ARCH_LIST` to target a different architecture.

To build manually in a Python 3.10 environment from the repo root, run

```bash
export CUDA_HOME=/usr/local/cuda-11.8
export PATH="$CUDA_HOME/bin:$PATH"
export CC=gcc-11 CXX=g++-11 MAX_JOBS=2
python -m pip install -r requirements.txt
python -m pip install -e . --no-build-isolation
```

Rebuild after editing CUDA headers. To debug, set `FLASH_DEBUG=1` before building. Set `FLASH_FAST_MATH=0` to disable fast math for the installed extension.

</details>

## Use

```python
import torch
from flash_acc_reg import flash_attn

def tensor(heads, length):
    return torch.randn(2, heads, length, 64, device="cuda",
                       dtype=torch.float16, requires_grad=True)

q = tensor(8, 129)
k = tensor(2, 257)
v = tensor(2, 257)
out = flash_attn(q, k, v, causal=True)
out.float().square().mean().backward()
print(out.shape)  # torch.Size([2, 8, 129, 64])
```

| Input | Contract |
|---|---|
| Q and output | `[B, H, Sq, D]` |
| K and V | `[B, Hkv, Skv, D]` with the same head count and length |
| Head counts | `Hkv` divides `H`. Use `Hkv = 1` for multi-query attention. |
| Head dimension | 32, 64, 80, 96, 128, 160, 192, 224 or 256 |
| Dtype and layout | FP16 on one CUDA device. The wrapper makes strided inputs contiguous. Vector loads require 16-byte alignment. |
| Mask | Dense by default. Set `causal=True` for bottom-right alignment. No dropout or arbitrary masks. |

Lengths must be positive and may end partway through a tile. In causal mode, query row `i` sees keys `j ≤ i + Skv − Sq`. When `Sq > Skv`, the first `Sq − Skv` rows are fully masked. They return **zero output and zero query gradient**. Earlier versions returned NaNs.

The low-level `_C.flash_fwd(q, k, v, causal)` returns the output and FP32 natural-log log-sum-exp of shape `[B, H, Sq]`, with `-inf` for empty rows. The autograd wrapper saves these tensors for backward.

## Test

```bash
python -m tests.smoke               # 54 small forward and backward cases
python -m pytest -q tests/test_edges.py
python -m pytest -q                 # full CUDA suite
```

**787 tests passed** on the tested GPU. The suite checks outputs, log-sum-exp, all three gradients and bitwise repeatability. It includes lengths up to 8,193, partial tiles, GQA/MQA, empty rows, large logits, non-default streams and rejected inputs. [Validation log](benchmarks/results/validation.txt)

[Rectangular tests](tests/test_edges.py) build a bottom-right mask explicitly and differentiate an FP32 reference. They use fixed absolute/relative tolerances of 0.002/0.001 for output, 0.006/0.003 for gradients and 0.00002/0.00001 for log-sum-exp. Empty outputs and query gradients must be exactly zero.

<details>
<summary>Check memory access, barriers and shared-memory races</summary>

With NVIDIA Compute Sanitizer on `PATH`, run

```bash
for tool in memcheck synccheck racecheck; do
    compute-sanitizer --error-exitcode 1 --tool "$tool" \
        --kernel-name kns=flashattn_ python -m tests.smoke || exit 1
done
```

All three checks completed on the 54 smoke cases with zero errors or reported hazards. These checks cover the custom kernels.

</details>

## Benchmarks

The main sweep compares the tuned kernels, [original revision 3702610](https://github.com/akshay919191/flashattn2/commit/3702610f2cabb286587b46b09a4ec9f23818f785) and PyTorch's forced Flash SDPA backend on the same GPU and inputs. Each pass covers batch 1, eight heads, three sequence lengths, three head dimensions and two masks.

| Pass | vs original | vs Flash SDPA | Faster than original | Faster than Flash SDPA |
|---|---:|---:|---:|---:|
| Forward | 1.048× | 1.059× | 18 / 18 | 17 / 18 |
| Backward | 1.032× | 0.815× | 17 / 18 | 0 / 18 |

Speedup is reference latency divided by tuned latency, summarized by the median of the per-case ratios. Ratios above 1 favor the tuned kernels. One backward case tied the original. Small differences are sensitive to laptop clock and power changes.

![Forward throughput for dense and causal attention at head dimensions 64, 128 and 256](docs/figures/fwd.png)

![Backward throughput for dense and causal attention at head dimensions 64, 128 and 256](docs/figures/bwd.png)

At D = 256, eight warps split the key rows for dK/dV. A two-stage pipeline fits under the GPU's shared-memory limit by permuting 16-byte chunks within rows. Both gradient kernels still recompute scores. [Tile choices, memory accounting and remaining bottlenecks](docs/kernels.md)

[Main CSV](benchmarks/results/compare.csv) · [Individual timings and environment](benchmarks/results/compare.json) · [Other dimensions](benchmarks/results/extra.csv) · [Supplemental timings](benchmarks/results/extra.json)

The supplemental sweep covers the six remaining dimensions at N = 2,048 with automatic SDPA backend selection. On this setup PyTorch's Flash backend rejected training at D = 224. Dense forward at D = 224 was about 1.5% slower than the original. These results are separate from the table and charts.

### Reproduce

```bash
# Quick comparison with the installed PyTorch Flash backend
python -m benchmarks.compare --dims 64 --seqlens 1024 --iters 9

# Rebuild the original commit in a temporary directory and regenerate results
bash benchmarks/reproduce.sh

# Redraw the charts from the recorded data without running CUDA
python -m benchmarks.plot
```

The reproduction script requires Git history containing `3702610`. It leaves the current checkout on its branch. The standalone benchmark supports `--sdpa-backend auto` for shapes unsupported by Flash SDPA.

<details>
<summary>Timing protocol</summary>

Each case uses five warmup calls per implementation and 21 CUDA-event samples. The benchmark rotates execution order, clears a 16 MiB scratch buffer before each timed region, and reports the median. Raw timings are in milliseconds. Backward excludes forward and uses a retained graph for PyTorch. The custom measurement calls the extension directly.

Reported TFLOP/s uses `4 × B × H × N² × D` for forward and `10 × B × H × N² × D` for backward, halved for causal attention. These are effective operation counts. They exclude extra recomputation and masking overhead. Older `fwd.csv` and `bwd.csv` files used other protocols and do not feed the charts.

</details>

## References

- [FlashAttention](https://arxiv.org/abs/2205.14135) and [FlashAttention-2](https://arxiv.org/abs/2307.08691)
- [FlashAttention API and mask conventions](https://github.com/Dao-AILab/flash-attention)
- [NVIDIA Ampere tuning guide](https://docs.nvidia.com/cuda/archive/12.5.1/ampere-tuning-guide/index.html)
