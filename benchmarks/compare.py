"""Interleave forward and backward latency measurements on the same CUDA inputs."""
import argparse
import csv
import importlib.util
import itertools
import json
import math
import statistics
from contextlib import nullcontext
from pathlib import Path

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.nn.functional import scaled_dot_product_attention as sdpa

from flash_acc_reg import _C


def load_baseline(path):
    spec = importlib.util.spec_from_file_location("baseline._C", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def timings(functions, warmup, iters, scratch):
    # Rotate the first implementation each round to distribute clock drift.
    names = list(functions)
    events = {name: [] for name in names}
    for _ in range(warmup):
        for fn in functions.values():
            fn()
    torch.cuda.synchronize()
    for i in range(iters):
        shift = i % len(names)
        for name in names[shift:] + names[:shift]:
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            scratch.zero_()
            start.record()
            functions[name]()
            end.record()
            events[name].append((start, end))
    torch.cuda.synchronize()
    return {name: [a.elapsed_time(b) for a, b in pairs] for name, pairs in events.items()}


def measure(args, modules, scratch, n, d, causal):
    shape = (args.batch, args.heads, n, d)
    qkv = tuple(torch.randn(shape, device="cuda", dtype=torch.float16) for _ in range(3))
    grad = torch.randn_like(qkv[0])
    inputs = tuple(x.detach().requires_grad_() for x in qkv)
    backend = sdpa_kernel(SDPBackend.FLASH_ATTENTION) if args.sdpa_backend == "flash" else nullcontext()
    with backend:
        ref = sdpa(*inputs, is_causal=causal)
        fwd = {"sdpa": lambda: sdpa(*qkv, is_causal=causal)}
        bwd = {"sdpa": lambda: torch.autograd.grad(ref, inputs, grad, retain_graph=True)}
        for name, mod in modules.items():
            fwd[name] = lambda m=mod: m.flash_fwd(*qkv, causal)
            out, lse = fwd[name]()
            bwd[name] = lambda m=mod, o=out, l=lse: m.flash_bwd(*qkv, o, grad, l, causal)
        for direction, functions, factor in [("fwd", fwd, 4), ("bwd", bwd, 10)]:
            times = timings(functions, args.warmup, args.iters, scratch)
            ms = {k: statistics.median(v) for k, v in times.items()}
            if not all(t > 0 and math.isfinite(t) for t in ms.values()):
                raise RuntimeError(f"invalid timings {ms}")
            flops = factor * args.batch * args.heads * n * n * d / (2 if causal else 1)
            row = dict(direction=direction, B=args.batch, H=args.heads, N=n, D=d, causal=causal)
            for name, value in ms.items():
                row[f"{name}_ms"] = value
                row[f"{name}_tflops"] = flops / value / 1e9
            row["vs_sdpa"] = ms["sdpa"] / ms["custom"]
            if "baseline" in ms:
                row["vs_baseline"] = ms["baseline"] / ms["custom"]
            yield row, times


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--dims", type=int, nargs="+", default=[64, 128, 256])
    parser.add_argument("--seqlens", type=int, nargs="+", default=[1024, 2048, 4096])
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=21)
    parser.add_argument("--sdpa-backend", choices=["flash", "auto"], default="flash")
    parser.add_argument("--baseline", type=Path, help="Path to a separately built _C*.so")
    parser.add_argument("--out", type=Path, help="Write CSV and JSON with individual samples")
    args = parser.parse_args()
    if min(args.batch, args.heads, args.iters, *args.seqlens) <= 0 or args.warmup < 0:
        parser.error("use positive sizes and iteration counts and nonnegative warmup")
    torch.manual_seed(42)
    modules = {"custom": _C}
    if args.baseline:
        modules["baseline"] = load_baseline(args.baseline)
    gpu = torch.cuda.get_device_properties(0)
    scratch = torch.empty(max(16 << 20, 4 * gpu.L2_cache_size), dtype=torch.uint8, device="cuda")
    metadata = dict(gpu=gpu.name, torch=torch.__version__, cuda=torch.version.cuda,
                    warmup=args.warmup, iters=args.iters, scratch_bytes=scratch.numel(),
                    dtype="float16", backend=args.sdpa_backend, seed=42)
    print(metadata, flush=True)
    rows, samples = [], []
    for n, d, causal in itertools.product(args.seqlens, args.dims, [False, True]):
        for row, times in measure(args, modules, scratch, n, d, causal):
            rows.append(row)
            samples.append(dict(direction=row["direction"], N=n, D=d, causal=causal, ms=times))
            base = f"  vs original {row['vs_baseline']:.3f}x" if args.baseline else ""
            print(f"{row['direction']}  N={n:5} D={d:3} causal={str(causal):5}  "
                  f"{row['custom_ms']:8.3f} ms  vs SDPA {row['vs_sdpa']:.3f}x{base}", flush=True)
    if args.out:
        args.out.parent.mkdir(exist_ok=True, parents=True)
        with args.out.open("w", newline="") as f:
            writer = csv.DictWriter(f, rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        args.out.with_suffix(".json").write_text(json.dumps(
            dict(**metadata, batch=args.batch, heads=args.heads, samples=samples), indent=2) + "\n")


if __name__ == "__main__":
    main()
