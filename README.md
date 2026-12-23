# flash-acc-reg

FP16 scaled dot-product attention for PyTorch, written in CUDA C++ and inline PTX. The kernels use Tensor Cores and FP32 accumulation. They process attention in tiles without storing the full attention matrix.

[Installation](#installation) · [Usage](#usage) · [Tests](#tests) · [Benchmarks](#benchmarks) · [Kernel design](docs/kernels.md)

## Installation

Build from source on Linux with Python 3.10+, an NVIDIA GPU with compute capability 8.0 or newer, and a CUDA toolkit with `nvcc` and a compatible C++17 compiler. Use CUDA 11.8 or newer with support for your GPU.

```bash
git clone https://github.com/akshay919191/flashattn2.git
cd flashattn2
python -m venv .venv
source .venv/bin/activate
```

Install [CUDA-enabled PyTorch](https://pytorch.org/get-started/locally/) for your platform and CUDA toolkit in the active environment. Then install the dependencies and build the extension.

```bash
python -m pip install -r requirements.txt
python -m pip install -e . --no-build-isolation
python -m tests.smoke
```

The build uses PyTorch's CUDA extension tools. Set `CUDA_HOME` if the toolkit is outside the default search path. For a build machine without a visible GPU, set `TORCH_CUDA_ARCH_LIST` to the target architectures. Rebuild after editing CUDA sources or headers.

## Usage

```python
import torch
from flash_acc_reg import flash_attn

def tensor(heads, length):
    return torch.randn(2, heads, length, 64, device="cuda",
                       dtype=torch.float16, requires_grad=True)

q = tensor(8, 1024)
k = tensor(2, 1024)
v = tensor(2, 1024)

out = flash_attn(q, k, v, causal=True)
out.float().square().mean().backward()
print(out.shape)  # torch.Size([2, 8, 1024, 64])
```

### API

`flash_attn(q, k, v, causal=False)` returns a tensor with the same shape and dtype as `q`.

| Parameter | Supported values |
|---|---|
| Query | `[batch, query_heads, query_length, head_dim]` |
| Key and value | `[batch, kv_heads, kv_length, head_dim]` |
| Head dimension | 32, 64, 80, 96, 128, 160, 192, 224, 256 |
| Head grouping | Multi-head, grouped-query and multi-query attention. The KV head count must divide the query head count. |
| Device and dtype | FP16 tensors on the same CUDA device. The wrapper makes strided inputs contiguous. Vector loads require 16-byte alignment. |
| Mask | Dense or bottom-right causal. Dropout and arbitrary masks are unsupported. |

Query and KV lengths may differ and need not be tile multiples. For causal attention, query row `i` sees keys `j ≤ i + kv_length − query_length`. Fully masked rows return zero output and zero query gradient.

For long, aligned inputs, backward reuses a single score tile for all three gradients. This path uses an FP32 workspace with one element per query element. Parallel additions can cause small differences in query gradients between runs. Enable `torch.use_deterministic_algorithms(True)` for deterministic backward. See [dispatch rules and memory requirements](docs/kernels.md).

## Tests

```bash
python -m pytest -q tests/test_edges.py
python -m pytest -q
```

The test suite checks outputs, log-sum-exp and all three gradients. It covers partial tiles, grouped heads, unequal lengths, fully masked rows, large logits, non-default streams, deterministic mode and invalid inputs. The [edge tests](tests/test_edges.py) use an explicit FP32 reference with fixed tolerances for rectangular attention.

[Validation log](benchmarks/results/validation.txt) · [Compute Sanitizer commands](benchmarks/README.md#compute-sanitizer)

## Benchmarks

The benchmark compares `flash_attn` with PyTorch `scaled_dot_product_attention` using its Flash backend. Both run on the same inputs through their public Python APIs. Forward and backward are timed separately.

The recorded sweep covers 18 configurations per pass with FP16 inputs, batch size 1, eight heads, and both dense and causal attention. Speedup is PyTorch latency divided by flash-acc-reg latency. Values above 1 favor flash-acc-reg.

| Pass | Median speedup | Cases with lower latency |
|---|---:|---:|
| Forward | 1.096× | 18 / 18 |
| Backward | 1.027× | 13 / 18 |

Backward was slower on five configurations, including all three dense cases at head dimension 128. These measurements describe one GPU and software stack. Run the benchmark locally to measure your workload.

![Forward throughput by sequence length, mask and head dimension](docs/figures/fwd.png)

![Backward throughput by sequence length, mask and head dimension](docs/figures/bwd.png)

```bash
python -m benchmarks.compare --dims 64 --seqlens 1024 --iters 10
bash benchmarks/reproduce.sh
```

[Methodology](benchmarks/README.md) · [Latency and throughput](benchmarks/results/compare.csv) · [Hardware, software and raw timings](benchmarks/results/compare.json)

## References

- [FlashAttention](https://arxiv.org/abs/2205.14135) and [FlashAttention-2](https://arxiv.org/abs/2307.08691)
- [FlashAttention API and mask conventions](https://github.com/Dao-AILab/flash-attention)
