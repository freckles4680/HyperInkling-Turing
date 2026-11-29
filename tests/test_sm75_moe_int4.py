"""kernels/sm75/moe_int4.cu against the dequantized weights (GPU, sm75 library)."""

import os
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
LIB = os.environ.get("HYPERINKLING_SM75_LIB", str(ROOT / "venv" / "hyperinkling_sm75.so"))

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_capability() != (7, 5)
    or not Path(LIB).exists(),
    reason="needs a Turing GPU and scripts/build-sm75-kernels.sh",
)

sys.path.insert(0, str(ROOT / "prepare"))
E, TOPK = 8, 4


@pytest.fixture(scope="module")
def lib():
    from vllm.models.inkling2.nvidia.ops import moe_int4_sm75

    lib = moe_int4_sm75.load_library(LIB)
    assert lib is not None, "rebuild: scripts/build-sm75-kernels.sh"
    return lib


def _experts(n, k, seed):
    import int4_awq
    from vllm.models.inkling2.nvidia.ops.moe_marlin import _repack_int4

    torch.manual_seed(seed)
    w = torch.randn(E, n, k, device="cuda") * 0.02
    q, z, s = int4_awq.quantize(w, clip_search=False)
    # What the kernel must compute: (q - zero) * scale rounded to fp16.
    dense = int4_awq.dequantize(q, z, s.half().float()).half().double()
    return _repack_int4(*int4_awq.to_awq_layout(q, z, s), k), dense


def _routing(tokens, seed, skew):
    """`[tokens, TOPK]` distinct experts a token; `skew` makes some rare, and two
    slots a token go to experts that are not local (ids outside 0..E-1)."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    weights = torch.linspace(1.0, skew, E + 4, device="cuda")
    ids = torch.multinomial(weights.expand(tokens, -1), TOPK, generator=g)
    ids = torch.where(ids >= E, torch.where(ids % 2 == 0, -1, ids + 100), ids)
    return ids.to(torch.int32)


def _run(lib, x, out, tensors, ids, top_k, n, k):
    """The GEMM as `MarlinExperts` runs it: tasks on the kernel, tails on Marlin."""
    import vllm._custom_ops as ops
    from vllm.model_executor.layers.quantization.utils.marlin_utils import (
        get_marlin_workspace,
    )
    from vllm.models.inkling2.nvidia.ops import moe_int4_sm75 as m
    from vllm.scalar_type import scalar_types

    qw, sc, zp = tensors
    plan = m.Plan(lib, ids, E)
    ones = torch.ones(ids.shape, dtype=torch.float32, device="cuda")

    def marlin(alignment, block_m):
        ops.moe_wna16_marlin_gemm(
            x, out, qw, None, sc, None, zp, get_marlin_workspace(x.device), *alignment,
            ones, moe_block_size=block_m, top_k=top_k, mul_topk_weights=False,
            b_q_type=scalar_types.uint4, size_m=x.shape[0], size_n=n, size_k=k,
            use_atomic_add=False, use_fp32_reduce=True, is_zp_float=False,
        )  # fmt: skip

    m.gemm(lib, x, out, qw, sc, zp, plan, top_k, marlin)
    torch.cuda.synchronize()
    return plan


@pytest.mark.parametrize("tokens", [1, 7, 40, 300, 1100, 2048])
@pytest.mark.parametrize("skew", [1.0, 30.0])
@pytest.mark.parametrize("shape", [(512, 256, TOPK), (256, 384, 1)])
def test_matches_dequantized(lib, tokens, skew, shape):
    n, k, top_k = shape
    tensors, dense = _experts(n, k, seed=n)
    ids = _routing(tokens, seed=tokens, skew=skew)
    if top_k == 1:
        ids = ids.reshape(-1, 1)
    rows = ids.numel()
    x = (torch.randn(rows // top_k, k, device="cuda") * 0.5).half()
    out = torch.full((rows, n), 7.0, device="cuda", dtype=torch.float16)
    plan = _run(lib, x, out, tensors, ids, top_k, n, k)
    flat = ids.flatten().long()
    local = (flat >= 0) & (flat < E)
    # Every local row is in one task or one tail block, once.
    in_tasks = sum(t[2] for t in plan.tasks.view(-1, 3).tolist())
    in_tails = sum(int((a[0] < rows).sum()) for _, a in plan.tails)
    assert in_tasks + in_tails == int(local.sum()) == plan.order.numel()
    src = torch.arange(rows, device="cuda") // top_k
    want = torch.einsum("rk,rnk->rn", x[src[local]].double(), dense[flat[local]])
    got = out[local].double()
    assert torch.isfinite(got).all()
    # fp16 accumulators: a few 1e-3 of the row's norm.
    err = (got - want).norm(dim=1) / want.norm(dim=1).clamp(min=1e-6)
    assert err.max() < 1e-2, err.max()
    assert (got - want).norm() / want.norm() < 3e-3
    # Rows of other experts are not written.
    assert (out[~local] == 7.0).all()


def test_same_routing_same_bits(lib):
    n, k = 512, 256
    tensors, _ = _experts(n, k, seed=3)
    ids = _routing(1500, seed=5, skew=10.0)
    x = (torch.randn(1500, k, device="cuda") * 0.5).half()
    outs = []
    for _ in range(2):
        out = torch.zeros((1500 * TOPK, n), device="cuda", dtype=torch.float16)
        _run(lib, x, out, tensors, ids, TOPK, n, k)
        outs.append(out)
    assert torch.equal(outs[0], outs[1])
