"""DFlash2 on the fp16 path (Turing): the draft's residual stream and the convs'
second halves pass fp16's range in the last layer, so they stay in fp32 up to the
next norm (vllm/models/inkling2/speculator.py, `_widen_residual`)."""

from types import SimpleNamespace

import pytest
import torch

from vllm.model_executor.models.qwen3_dflash2 import _grouped_conv
from vllm.models.inkling2.speculator import _wide_finish, _WideResidualNorm

DEVICE = "cuda"
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


def test_wide_norm_survives_fp16_overflow():
    g = torch.Generator().manual_seed(3)
    hidden = 2304
    weight = (torch.rand(hidden, generator=g) + 0.5).half().to(DEVICE)
    norm = _WideResidualNorm(SimpleNamespace(weight=weight, variance_epsilon=1e-6))
    residual = (torch.randn(8, hidden, generator=g) * 900).to(DEVICE)
    residual[:, 7] = 6.0e4  # as layer 4's stream
    branch = (torch.randn(8, hidden, generator=g) * 300).to(DEVICE)
    branch[:, 7] = 3.0e4  # the sum is past 65504
    out, wide = norm(branch, residual.half())
    assert out.dtype == torch.float16 and wide.dtype == torch.float32
    total = residual.half().float() + branch
    ref = total * torch.rsqrt(total.pow(2).mean(-1, keepdim=True) + 1e-6)
    ref = ref * weight.float()
    assert torch.isfinite(out).all()
    torch.testing.assert_close(out.float(), ref, atol=2e-3, rtol=2e-3)
    # First layer: no residual yet.
    first = norm(branch.half())
    assert first.dtype == torch.float16 and torch.isfinite(first).all()


@pytest.mark.parametrize("rows", [8, 48])
def test_wide_conv_finish_matches_reference(rows):
    g = torch.Generator().manual_seed(5)
    hidden, group, taps, block = 2304, 16, 2, 8
    base = torch.randn(2, taps, hidden, generator=g).half().to(DEVICE)
    conv = SimpleNamespace(base_kernel=base, block_size=block, group_size=group)
    x = (torch.randn(rows, hidden, generator=g) * 2000).half().to(DEVICE)
    # As the layer passes them: one half of [rows, 2, taps, groups].
    delta = (torch.randn(rows, 2, taps, hidden // group, generator=g) * 20).half()
    delta = delta.to(DEVICE)[:, 1]
    out = _wide_finish(conv)(x, delta)
    assert out.dtype == torch.float32 and torch.isfinite(out).all()
    ref = _grouped_conv(
        x.cpu().float(), delta.cpu().float(), base[1].cpu().float(),
        block, hidden // group, group, taps,
    )  # fmt: skip
    assert ref.abs().max() > 65504  # past fp16: the case this path exists for
    torch.testing.assert_close(out.cpu(), ref, atol=1e-2, rtol=1e-4)
