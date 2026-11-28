"""Turing (sm75): the W8A16 tensor-core kernel (kernels/sm75/w8_gemm.cu) against the
Triton GEMV it replaces at decode and verify size, at the model's shapes.

    scripts/build-sm75-kernels.sh
    venv/bin/python -m pytest -q -s tests/test_sm75_w8.py

Both kernels keep products and the group scales in fp32 and differ only in summation
order: the outputs must be as close to an fp64 reference as the Triton kernel's (fp16
rounding of the output), and repeat bit for bit.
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


@pytest.mark.parametrize("m", [1, 2, 3, 5, 8])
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
