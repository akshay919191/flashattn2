# Benchmark protocol

Run from the project root after [installation](../README.md#installation). The two implementations are the public `flash_acc_reg.flash_attn` function and PyTorch `scaled_dot_product_attention`. PyTorch's Flash backend is selected explicitly by default.

```bash
# Recreate the published CSV, raw timing samples and both figures
bash benchmarks/reproduce.sh

# Save a separate sweep
python -m benchmarks.compare --batch 2 --heads 16 --dims 64 128 \
    --seqlens 1024 2048 --warmup 5 --iters 30 --out build/attention.csv
python -m benchmarks.plot --csv build/attention.csv --out build/figures
```

Use `--sdpa-backend auto` if the forced Flash backend does not support a shape on your GPU. Backend selection is recorded in the JSON. Keep results for different backend policies separate.

## Measurement

- The default sweep uses FP16 inputs, batch size 1, eight heads, head dimensions 64, 128 and 256, lengths 1,024, 2,048 and 4,096, and dense and causal masks. Q, K and V have the same shape.
- Each implementation receives identical tensor values and upstream gradients. Forward is measured without gradient tracking. Backward uses `torch.autograd.grad` on retained graphs constructed before timing. Backward includes preparation, accumulation and output conversion.
- Each implementation gets five warmups and 30 CUDA-event measurements. Execution order alternates between rounds. A scratch buffer of at least 16 MiB is cleared before each timed call, outside the timed interval.
- The CSV reports median milliseconds and effective TFLOP/s for each case. The operation counts are `4 × B × H × N² × D` forward and `10 × B × H × N² × D` backward, halved for causal masks.
- Speedup is PyTorch latency divided by flash-acc-reg latency. The summary uses the median of these per-case ratios. Ratios above 1 favor flash-acc-reg. The hardware and software versions for the published run are in [compare.json](results/compare.json). Small differences can vary with clock speed and concurrent GPU use.

## Compute Sanitizer

With [NVIDIA Compute Sanitizer](https://docs.nvidia.com/compute-sanitizer/ComputeSanitizer/index.html) available on `PATH`, run the checks from the project root.

```bash
for tool in memcheck synccheck racecheck; do
    compute-sanitizer --error-exitcode 1 --tool "$tool" \
        --kernel-name kns=flashattn_ python -m tests.smoke || exit 1
done
```

The filter checks the custom CUDA kernels. Smoke cases cover both backward paths. These diagnostics complement the numerical reference checks in [tests](../tests/).
