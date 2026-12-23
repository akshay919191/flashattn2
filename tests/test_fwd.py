"""Compare the CUDA forward pass with float32 PyTorch SDPA."""
import math
import pytest
import torch
import torch.nn.functional as F

if torch.cuda.is_available():
    from flash_acc_reg import _C as ext

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


DTYPES = [torch.float16]
HEAD_DIMS = [32, 64, 80, 96, 128, 160, 192, 224, 256]
SEQLENS = [1, 7, 33, 64, 100, 127, 128, 129, 255, 333, 512, 1000, 1024, 2048, 4095, 4096]
ATOL_FLOOR = {torch.float16: 1e-3}


def ref_sdpa(q, k, v, causal):
    return F.scaled_dot_product_attention(q.float(), k.float(), v.float(), is_causal=causal)


def ref_lse(q, k, causal):
    s = (q.float() @ k.float().transpose(-1, -2)) / math.sqrt(q.size(-1))
    if causal:
        n = q.size(-2)
        mask = torch.ones(n, n, dtype=torch.bool, device=q.device).triu(1)
        s = s.masked_fill(mask, float("-inf"))
    return torch.logsumexp(s, dim=-1)


def make_qkv(B, H, N, D, dtype, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    mk = lambda: torch.randn(B, H, N, D, device="cuda", dtype=dtype, generator=g)
    return mk(), mk(), mk()


def check(o, o_base, o_ref, dtype, name="O"):
    assert torch.isfinite(o.float()).all(), f"{name} has NaN/Inf"
    err = (o.float() - o_ref).abs().max().item()
    base = (o_base.float() - o_ref).abs().max().item()
    tol = 2.0 * base + ATOL_FLOOR[dtype]
    assert err <= tol, f"{name}: max err {err:.3e} > tol {tol:.3e} (sdpa low-prec err {base:.3e})"


@pytest.mark.parametrize("dtype", DTYPES, ids=lambda d: str(d).split(".")[-1])
@pytest.mark.parametrize("causal", [False, True], ids=["full", "causal"])
@pytest.mark.parametrize("D", HEAD_DIMS)
@pytest.mark.parametrize("N", SEQLENS)
def test_fwd(N, D, causal, dtype):
    B, H = (2, 4) if N <= 1024 else (1, 2)
    q, k, v = make_qkv(B, H, N, D, dtype)
    o, L = ext.flash_fwd(q, k, v, causal)

    assert o.shape == q.shape and o.dtype == dtype
    o_ref = ref_sdpa(q, k, v, causal)
    o_base = F.scaled_dot_product_attention(q, k, v, is_causal=causal)
    check(o, o_base, o_ref, dtype)

    assert L.shape == (B, H, N) and L.dtype == torch.float32
    torch.testing.assert_close(L, ref_lse(q, k, causal), atol=2e-2, rtol=0)


@pytest.mark.parametrize("causal", [False, True], ids=["full", "causal"])
def test_fwd_large_magnitude(causal):
    """Stress softmax stability with large logits."""
    q, k, v = make_qkv(1, 2, 512, 64, torch.float16)
    q, k = q * 8, k * 8
    o, _ = ext.flash_fwd(q, k, v, causal)
    assert torch.isfinite(o.float()).all()
    check(o, F.scaled_dot_product_attention(q, k, v, is_causal=causal),
          ref_sdpa(q, k, v, causal), torch.float16)


def test_fwd_deterministic():
    q, k, v = make_qkv(2, 4, 1024, 128, torch.float16)
    o1, _ = ext.flash_fwd(q, k, v, True)
    o2, _ = ext.flash_fwd(q, k, v, True)
    assert torch.equal(o1, o2)


@pytest.mark.parametrize("D", [7, 8, 48, 72, 112, 248, 257, 264])
def test_fwd_rejects_bad_headdim(D):
    q, k, v = make_qkv(1, 1, 64, D, torch.float16)
    with pytest.raises(RuntimeError, match="head dimension|D must"):
        ext.flash_fwd(q, k, v, False)
