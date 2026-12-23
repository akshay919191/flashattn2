"""Compare the CUDA backward pass with float32 PyTorch SDPA."""
import pytest
import torch
import torch.nn.functional as F

if torch.cuda.is_available():
    from flash_acc_reg import _C as ext

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


DTYPES = [torch.float16]
HEAD_DIMS = [32, 64, 80, 96, 128, 160, 192, 224, 256]
SEQLENS = [1, 7, 33, 64, 100, 127, 128, 129, 255, 333, 512, 1000, 1024, 2048, 4095, 4096]
REL_FLOOR = {torch.float16: 2e-3}  # relative to max|ref|


def make_qkvdo(B, H, N, D, dtype, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    mk = lambda: torch.randn(B, H, N, D, device="cuda", dtype=dtype, generator=g)
    return mk(), mk(), mk(), mk()


def ref_grads(q, k, v, do, causal, dtype=torch.float32):
    qs, ks, vs = [t.detach().to(dtype).requires_grad_() for t in (q, k, v)]
    o = F.scaled_dot_product_attention(qs, ks, vs, is_causal=causal)
    return torch.autograd.grad(o, (qs, ks, vs), do.to(dtype))


def check(name, g, g_base, g_ref, dtype):
    assert torch.isfinite(g.float()).all(), f"{name} has NaN/Inf"
    err = (g.float() - g_ref).abs().max().item()
    base = (g_base.float() - g_ref).abs().max().item()
    floor = REL_FLOOR[dtype] * max(g_ref.abs().max().item(), 1.0)
    tol = 2.0 * base + floor
    assert err <= tol, f"{name}: max err {err:.3e} > tol {tol:.3e} (sdpa low-prec err {base:.3e})"


@pytest.mark.parametrize("dtype", DTYPES, ids=lambda d: str(d).split(".")[-1])
@pytest.mark.parametrize("causal", [False, True], ids=["full", "causal"])
@pytest.mark.parametrize("D", HEAD_DIMS)
@pytest.mark.parametrize("N", SEQLENS)
def test_bwd(N, D, causal, dtype):
    B, H = (2, 4) if N <= 1024 else (1, 2)
    q, k, v, do = make_qkvdo(B, H, N, D, dtype)

    o, L = ext.flash_fwd(q, k, v, causal)
    dq, dk, dv = ext.flash_bwd(q, k, v, o, do, L, causal)

    for name, g, ref in (("dQ", dq, q), ("dK", dk, k), ("dV", dv, v)):
        assert g.shape == ref.shape, f"{name} shape {g.shape} != {ref.shape}"
        assert g.dtype == dtype, f"{name} dtype {g.dtype}"

    rq, rk, rv = ref_grads(q, k, v, do, causal, torch.float32)
    bq, bk, bv = ref_grads(q, k, v, do, causal, dtype)
    check("dQ", dq, bq, rq, dtype)
    check("dK", dk, bk, rk, dtype)
    check("dV", dv, bv, rv, dtype)


def test_bwd_deterministic():
    """PyTorch deterministic mode must use the single-writer dQ path."""
    q, k, v, do = make_qkvdo(2, 4, 1024, 128, torch.float16)
    o, L = ext.flash_fwd(q, k, v, True)
    enabled = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        torch.use_deterministic_algorithms(True)
        a = ext.flash_bwd(q, k, v, o, do, L, True)
        b = ext.flash_bwd(q, k, v, o, do, L, True)
    finally:
        torch.use_deterministic_algorithms(enabled, warn_only=warn_only)
    for first, second in zip(a, b):
        assert torch.equal(first, second)


@pytest.mark.parametrize("D", [7, 8, 48, 72, 112, 248, 257, 264])
def test_bwd_rejects_bad_headdim(D):
    q = torch.randn(1, 1, 64, D, device="cuda", dtype=torch.float16)
    L = torch.zeros(1, 1, 64, device="cuda", dtype=torch.float32)
    with pytest.raises(RuntimeError, match="head dimension|D must"):
        ext.flash_bwd(q, q, q, q, q, L, False)
