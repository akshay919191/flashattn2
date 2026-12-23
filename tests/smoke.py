"""Small shapes for Compute Sanitizer. No reference kernels in the measured region."""
import torch

from flash_acc_reg import flash_attn


def main():
    torch.manual_seed(42)
    count = 0
    for d in [32, 64, 80, 96, 128, 160, 192, 224, 256]:
        shapes = [(64, 128), (65, 63), (1, 17)]
        if d in (64, 128, 192, 256):
            shapes.append((576, 512))
        for sq, sk in shapes:
            for causal in (False, True):
                args = tuple(torch.randn(1, h, n, d, device="cuda", dtype=torch.float16,
                                         requires_grad=True)
                             for h, n in [(2, sq), (1, sk), (1, sk)])
                out = flash_attn(*args, causal=causal)
                grads = torch.autograd.grad(out.sum(), args)
                assert all(t.isfinite().all() for t in (out, *grads)), (d, sq, sk, causal)
                count += 1
    print(f"Passed {count} forward and backward cases on {torch.cuda.get_device_name()}")


if __name__ == "__main__":
    main()
