"""Small independent oracle for rectangular masks, tile tails and grouped heads."""

import math

import pytest
import torch

if torch.cuda.is_available():
    from flash_acc_reg import _C, flash_attn

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
DIMS = [32, 64, 80, 96, 128, 160, 192, 224, 256]


def inputs(sq, sk, hkv, d, *, batch=2):
    generator = torch.Generator(device="cuda").manual_seed(203)
    return tuple(
        torch.randn(batch, h, n, d, generator=generator, device="cuda",
                    dtype=torch.float16, requires_grad=True)
        for h, n in [(4, sq), (hkv, sk), (hkv, sk)]
    )


def reference(q, k, v, causal):
    # Construct the mask explicitly. SDPA's rectangular is_causal mask is upper left.
    group = q.size(1) // k.size(1)
    sq, sk = q.size(2), k.size(2)
    k, v = (x.repeat_interleave(group, dim=1) for x in (k, v))
    scores = (q @ k.transpose(-2, -1)) / math.sqrt(q.size(-1))
    if causal:
        mask = torch.ones(sq, sk, device=q.device, dtype=torch.bool).tril(sk - sq)
        scores = scores.masked_fill(~mask, -torch.inf)
    lse = torch.logsumexp(scores, dim=-1)
    empty = torch.isneginf(lse).unsqueeze(-1)
    probs = scores.masked_fill(empty, 0).softmax(-1).masked_fill(empty, 0)
    return probs @ v, lse


@pytest.mark.parametrize("d", DIMS)
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("sq,sk,hkv", [
    (1, 257, 1), (15, 17, 2), (31, 32, 4), (63, 65, 2), (64, 128, 1),
    (65, 63, 4), (128, 64, 2), (129, 1, 1), (193, 127, 2), (257, 259, 4),
])
def test_rectangular(sq, sk, hkv, d, causal):
    qkv = inputs(sq, sk, hkv, d)
    oracle = tuple(x.detach().float().requires_grad_() for x in qkv)
    ref, ref_lse = reference(*oracle, causal)
    out = flash_attn(*qkv, causal=causal)
    raw, lse = _C.flash_fwd(*qkv, causal)
    assert torch.equal(raw, out)
    torch.testing.assert_close(out.float(), ref, atol=0.002, rtol=0.001)
    torch.testing.assert_close(lse, ref_lse, atol=2e-5, rtol=1e-5)
    grad = torch.randn(out.shape, device=out.device, dtype=out.dtype,
                       generator=torch.Generator(device="cuda").manual_seed(317))
    actual = torch.autograd.grad(out, qkv, grad)
    expected = torch.autograd.grad(ref, oracle, grad.float())
    for got, want in zip(actual, expected):
        assert torch.isfinite(got).all()
        torch.testing.assert_close(got.float(), want, atol=0.006, rtol=0.003)
    if causal and sq > sk:
        assert torch.count_nonzero(out[:, :, :sq - sk]) == 0
        assert torch.count_nonzero(actual[0][:, :, :sq - sk]) == 0
        assert torch.isneginf(lse[:, :, :sq - sk]).all()


@pytest.mark.parametrize("d", [64, 128, 192, 256])
def test_uniform_logits(d):
    q, k, v = inputs(65, 129, 4, d)
    out, lse = _C.flash_fwd(torch.zeros_like(q), torch.zeros_like(k), v)
    assert torch.equal(out, v.float().mean(2, keepdim=True).expand_as(out).half())
    torch.testing.assert_close(lse, torch.full_like(lse, math.log(129)), atol=1e-6, rtol=0)


def test_stream_and_strided_input():
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        args = tuple(x[..., ::2] for x in inputs(65, 67, 2, 128))
        assert not args[0].is_contiguous()
        out = flash_attn(*args)
        grads = torch.autograd.grad(out.sum(), args)
        ref, _ = reference(*(x.float() for x in args), False)
        expected = torch.autograd.grad(ref.sum(), args)
    stream.synchronize()
    torch.testing.assert_close(out.float(), ref, atol=0.002, rtol=0.001)
    for got, want in zip(grads, expected):
        torch.testing.assert_close(got, want, atol=0.006, rtol=0.003)


def test_validation():
    q, k, v = inputs(64, 64, 2, 64, batch=1)
    for args, error in [
        ((q, k, v[:, :1]), "head counts"),
        ((q[:, :3], k, v), "divisible"),
        ((q.float(), k, v), "float16"),
        ((q.bfloat16(), k, v), "float16"),
        ((q, k, v[:, :, :-1].contiguous()), "sequence lengths"),
        ((q[:, :, :0], k, v), "positive"),
        ((q, k[:, :, :0], v[:, :, :0]), "positive"),
        ((q.transpose(-1, -2), k, v), "contiguous"),
        ((torch.empty(q.numel()+1, device="cuda", dtype=q.dtype)[1:].view_as(q), k, v), "aligned"),
    ]:
        with pytest.raises(RuntimeError, match=error):
            _C.flash_fwd(*args)
    with pytest.raises(ValueError, match="CUDA"):
        flash_attn(q.cpu(), k, v)
    out, lse = _C.flash_fwd(q, k, v)
    with pytest.raises(RuntimeError, match="float32"):
        _C.flash_bwd(q, k, v, out, out, lse.half())
    with pytest.raises(RuntimeError, match="dO shape"):
        _C.flash_bwd(q, k, v, out, k, lse)


@pytest.mark.parametrize("d", [64, 128, 256])
def test_causal_boundary(d):
    # The last visible key must contribute, and all later keys must be invisible.
    q, k, v = inputs(65, 129, 1, d, batch=1)
    q, k = torch.zeros_like(q), torch.zeros_like(k)
    v = torch.zeros_like(v)
    v[:, :, 64] = 65
    v[:, :, 65:] = 130
    v.requires_grad_()
    out = flash_attn(q, k, v, causal=True)
    assert (out[:, :, 0] == 1).all()
    (dv,) = torch.autograd.grad(out[:, :, 0].sum(), (v,))
    assert torch.count_nonzero(dv[:, :, 65:]) == 0
    assert (dv[:, :, :65] == torch.tensor(4 / 65, device="cuda", dtype=dv.dtype)).all()


@pytest.mark.parametrize("causal", [False, True])
def test_long_sequence(causal):
    # Cross multiple tiles with a one-row tail. Use fused SDPA to bound oracle memory.
    gen = torch.Generator(device="cuda").manual_seed(808)
    q, k, v, grad = torch.randn(4, 1, 1, 8193, 128, device="cuda",
                                dtype=torch.half, generator=gen)
    args = tuple(t.requires_grad_() for t in (q, k, v))
    out = flash_attn(*args, causal=causal)
    expected = torch.nn.functional.scaled_dot_product_attention(*args, is_causal=causal)
    torch.testing.assert_close(out, expected, atol=0.002, rtol=0.002)
    for actual, ref in zip(torch.autograd.grad(out, args, grad),
                           torch.autograd.grad(expected, args, grad)):
        torch.testing.assert_close(actual, ref, atol=0.006, rtol=0.004)


@pytest.mark.parametrize("d", DIMS)
@pytest.mark.parametrize("sq,sk,hkv", [(512, 640, 1), (640, 512, 2)])
@pytest.mark.parametrize("causal", [False, True])
def test_fused_gradients(sq, sk, hkv, d, causal):
    """Exercise packed dQ across groups, batches and fully masked query tiles."""
    args = inputs(sq, sk, hkv, d)
    oracle = tuple(x.detach().float().requires_grad_() for x in args)
    ref, _ = reference(*oracle, causal)
    out = flash_attn(*args, causal=causal)
    grad = torch.randn(out.shape, device=out.device, dtype=out.dtype,
                       generator=torch.Generator(device="cuda").manual_seed(119))
    expected = torch.autograd.grad(ref, oracle, grad.float())
    actual = torch.autograd.grad(out, args, grad, retain_graph=True)
    repeat = torch.autograd.grad(out, args, grad)
    for got, again, target in zip(actual, repeat, expected):
        for result in (got, again):
            torch.testing.assert_close(result.float(), target, atol=0.006, rtol=0.003)
    for i in (1, 2):
        assert torch.equal(actual[i], repeat[i])
    if causal and sq > sk:
        assert torch.count_nonzero(actual[0][:, :, :sq - sk]) == 0
