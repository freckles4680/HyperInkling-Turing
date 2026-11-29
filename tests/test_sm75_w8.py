"""Turing (sm75): the W8A16 tensor-core kernel (kernels/sm75/w8_gemm.cu) against the
Triton GEMV it replaces at decode and verify size (1-64 rows), at the model's shapes.

    scripts/build-sm75-kernels.sh
    venv/bin/python -m pytest -q -s tests/test_sm75_w8.py

Both kernels keep products and the group scales in fp32 and differ only in summation
order: the outputs must be as close to an fp64 reference as the Triton kernel's (fp16
rounding of the output), and repeat bit for bit.

test_dequant_*: the prefill linears' fused dequantization (`_w8_dequant_kernel`, above 64
rows, then cuBLAS) bit for bit against the elementwise one it replaced.
"""

import os
from pathlib import Path

import pytest
import torch

from vllm.models.inkling2.nvidia.ops import linear_w8 as L

REPO = Path(__file__).resolve().parent.parent
LIB = Path(os.environ.get("HYPERINKLING_SM75_LIB") or REPO / "venv/hyperinkling_sm75.so")

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

# name: N, K, segment starts (the full layers' q side, k, v from three inputs)
SHAPES = {
    "qkvr": (8600, 2304, None),
    "qkvr3": (8600, 2304, (6552, 7576)),
    "wo": (2304, 3072, None),
    "odd": (1000, 640, (104, 520)),  # segments not on 16-channel tiles
}


def _lib():
    if not LIB.exists():
        pytest.skip(f"{LIB} is not built (scripts/build-sm75-kernels.sh)")
    lib = L.load_tc_library(str(LIB))
    if lib is None:
        pytest.skip(f"{LIB} has no W8 kernel: scripts/build-sm75-kernels.sh")
    return lib


def _reference(x3, q, s, m, c1, c2):
    w = L.dequantize_int8(q, s).double()
    y = torch.empty((m, q.shape[0]), dtype=torch.float64, device=x3.device)
    for seg, (lo, hi) in enumerate(((0, c1), (c1, c2), (c2, q.shape[0]))):
        if hi > lo:
            y[:, lo:hi] = x3[seg * m : (seg + 1) * m].double() @ w[lo:hi].T
    return y


@pytest.mark.parametrize("m", [1, 2, 3, 5, 8, 9, 16, 17, 30, 48, 64])
@pytest.mark.parametrize("name", list(SHAPES))
@pytest.mark.parametrize("fp32_out", [False, True])
def test_against_gemv(name, m, fp32_out):
    lib = _lib()
    n, k, segs = SHAPES[name]
    g = torch.Generator(device="cuda").manual_seed(m * 1000 + n)
    weight = torch.randn(n, k, device="cuda", dtype=torch.float16, generator=g) * 0.02
    q, s = L.quantize_int8(weight)
    c1, c2 = segs or (n, n)
    x3 = torch.randn((3 if segs else 1) * m, k, device="cuda", dtype=torch.float16, generator=g)
    dtype = torch.float32 if fp32_out else torch.float16
    want = _reference(x3, q, s, m, c1, c2)
    new = L.w8_tc_sm75(x3, q, s, torch.empty((m, n), dtype=dtype, device="cuda"), m, c1, c2, lib)
    again = L.w8_tc_sm75(x3, q, s, torch.empty_like(new), m, c1, c2, lib)
    assert torch.equal(new, again)
    old = torch.empty((m, n), dtype=dtype, device="cuda")
    tile = L.sm75_gemv_tile(m, n)
    if segs and c1 % tile[1] == 0 and c2 % tile[1] == 0:
        L.gemv3_sm75(x3, q, s, old, c1, c2, tile)
    else:
        for seg, (lo, hi) in enumerate(((0, c1), (c1, c2), (c2, n))):
            if hi > lo:
                L.gemv_sm75(x3[seg * m : (seg + 1) * m], q[lo:hi], s[lo:hi], old[:, lo:hi], tile)
    err_new = (new.double() - want).abs().max().item()
    err_old = (old.double() - want).abs().max().item()
    scale = want.abs().max().item()
    # fp32 out: both within fp32 summation noise; fp16 out: within one fp16 step of the
    # largest output of the old kernel's error.
    bound = scale * (1e-5 if fp32_out else 2 ** -10)
    assert err_new <= err_old + bound, (err_new, err_old)
    assert (new.double() - old.double()).abs().max().item() <= 2 * bound


@pytest.mark.parametrize("name", list(SHAPES))
def test_rows_as_the_8_row_kernel(name):
    """Above 8 rows (`w8_gemm_rows_kernel`) every row is what the 1-8 row kernel gives it:
    one request's verify step and six requests' give a token the same bits."""
    lib = _lib()
    n, k, segs = SHAPES[name]
    g = torch.Generator(device="cuda").manual_seed(n)
    q, s = L.quantize_int8(torch.randn(n, k, device="cuda", dtype=torch.float16, generator=g) * 0.02)
    c1, c2 = segs or (n, n)
    parts = 3 if segs else 1
    m = 43
    x3 = torch.randn(parts * m, k, device="cuda", dtype=torch.float16, generator=g)
    many = L.w8_tc_sm75(x3, q, s, torch.empty((m, n), dtype=torch.float16, device="cuda"), m, c1, c2, lib)
    for lo in range(0, m, 8):
        rows = min(8, m - lo)
        x = torch.cat([x3[p * m + lo : p * m + lo + rows] for p in range(parts)])
        few = L.w8_tc_sm75(x, q, s, torch.empty((rows, n), dtype=torch.float16, device="cuda"), rows, c1, c2, lib)
        assert torch.equal(many[lo : lo + rows], few)


def test_dequant_codes():
    """`_w8_dequant_kernel` (prefill linears above 64 rows) against the elementwise
    `q.to(fp16) * scale.to(fp16)` it replaces: every int8 code times every finite bf16
    scale, bit for bit."""
    codes = torch.arange(-128, 128, dtype=torch.int16).to(torch.int8).cuda()
    scales = torch.arange(0, 65536, dtype=torch.int32).to(torch.int16).view(torch.bfloat16).cuda()
    scales = scales[torch.isfinite(scales.float())]
    for chunk in scales.split(8192):
        n = chunk.shape[0]
        q = codes[None].expand(n, 256).contiguous()  # two groups of 128 a row
        s = chunk[:, None].expand(n, 2).contiguous()
        want = (q.half().unflatten(1, (-1, L.GROUP)) * s.half()[..., None]).flatten(1)
        got = torch.empty_like(want)
        L._w8_dequant_kernel[(n, 1)](
            q, s, got, 256, q.stride(0), s.stride(0), got.stride(0), GROUP_K=L.GROUP, BK=1024
        )
        assert torch.equal(want.view(torch.int16), got.view(torch.int16))


@pytest.mark.parametrize("name", ["qkvr", "wo", "odd"])
@pytest.mark.parametrize("m", [65, 600, 2048])
def test_dequant_linear(name, m, monkeypatch):
    """The prefill linear with the fused dequantization, into a contiguous and a strided
    `out`, bit for bit against the elementwise path (HYPERINKLING_SM75_W8_DEQUANT=0)."""
    n, k, _ = SHAPES[name]
    torch.manual_seed(m)
    q, scale = L.quantize_int8(torch.randn(n, k, device="cuda", dtype=torch.bfloat16) * 0.02)
    x = torch.randn(m, k, device="cuda", dtype=torch.float16)
    outs = []
    for flag in ("0", "1"):
        monkeypatch.setenv("HYPERINKLING_SM75_W8_DEQUANT", flag)
        L._fused_dequant.cache_clear()
        wide = torch.empty(m, n + 64, device="cuda", dtype=torch.float16)
        outs.append([
            L._w8_matmul_sm75(x, q, scale, torch.empty(m, n, device="cuda", dtype=torch.float16)),
            L._w8_matmul_sm75(x, q, scale, wide[:, 64:]),
        ])  # fmt: skip
    L._fused_dequant.cache_clear()
    for a, b in zip(*outs):
        assert torch.equal(a, b)
