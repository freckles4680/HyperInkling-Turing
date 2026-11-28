"""DFlash2's draft attention (BlockDraftImpl, vllm/models/inkling2/nvidia/dspark.py):
FlashAttention's metadata into `block_decode_attention`, against a torch reference.
On Turing in fp16, through the register kernel (venv/hyperinkling_sm75.so)."""

import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

REPO = Path(__file__).resolve().parent.parent
os.environ.setdefault("HYPERINKLING_SM75_LIB", str(REPO / "venv/hyperinkling_sm75.so"))

from vllm.models.inkling2.nvidia.dspark import BlockDraftImpl  # noqa: E402

DEVICE = "cuda"
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


def _act_dtype() -> torch.dtype:
    return torch.float16 if torch.cuda.get_device_capability() < (8, 0) else torch.bfloat16


@pytest.mark.parametrize("fp8", [False, True])
@pytest.mark.parametrize(
    "sliding_window, context_lens",
    [
        (None, [0, 5, 40, 150]),
        (24, [0, 5, 40, 150]),
        # The drafter's own window, past its edge.
        (2048, [0, 2040, 2100, 3000]),
    ],
)
def test_block_draft_attention_matches_reference(sliding_window, context_lens, fp8):
    g = torch.Generator().manual_seed(7)
    dtype = _act_dtype()
    cache_dtype = torch.float8_e4m3fn if fp8 else dtype
    block, heads, kv_heads, dim, page = 8, 32, 8, 128, 16
    pages = (max(context_lens) + block) // page + 2
    num_reqs = len(context_lens)

    impl = BlockDraftImpl.__new__(BlockDraftImpl)
    impl.num_heads, impl.head_size, impl.num_kv_heads, impl.block = (
        heads,
        dim,
        kv_heads,
        block,
    )
    impl.window = sliding_window - 1 + block if sliding_window else 0

    # The model's [blocks, page, kv_heads, (K | V)] cache, as the impl sees it
    # (it transposes back); requests own shuffled pages.
    kv = torch.randn(num_reqs * pages, page, kv_heads, 2 * dim, generator=g)
    kv = kv.to(cache_dtype).to(DEVICE)
    kv_cache = kv.transpose(1, 2)
    perm = torch.randperm(num_reqs * pages, generator=g).int().to(DEVICE)
    block_table = perm.view(num_reqs, pages)
    seq_lens = torch.tensor([n + block for n in context_lens], dtype=torch.int32)
    md = SimpleNamespace(
        seq_lens=seq_lens.to(DEVICE),
        block_table=block_table,
        query_start_loc=(torch.arange(num_reqs + 1) * block).int().to(DEVICE),
    )
    # Two padding requests' rows past the real ones, as a CUDA graph pads.
    q = torch.randn((num_reqs + 2) * block, heads, dim, generator=g).to(dtype).to(DEVICE)
    out = torch.zeros(q.shape[0], heads * dim, dtype=dtype, device=DEVICE)
    impl.forward(None, q, None, None, kv_cache, md, out)

    key_cache, value_cache = kv.split(dim, dim=-1)
    out = out.view(-1, heads, dim)
    for r, n in enumerate(context_lens):
        rows = torch.cat(
            [torch.arange(p * page, (p + 1) * page) for p in block_table[r].tolist()]
        )
        start = max(0, n - (sliding_window - 1)) if sliding_window else 0
        group = heads // kv_heads
        keys = key_cache.flatten(0, 1)[rows[start : n + block]].float()
        vals = value_cache.flatten(0, 1)[rows[start : n + block]].float()
        keys, vals = keys.repeat_interleave(group, 1), vals.repeat_interleave(group, 1)
        qs = q[r * block : (r + 1) * block].float()
        scores = torch.einsum("qhd,khd->hqk", qs, keys) * dim**-0.5
        ref = torch.einsum("hqk,khd->qhd", scores.softmax(-1), vals)
        torch.testing.assert_close(
            out[r * block : (r + 1) * block].float(), ref, atol=2e-2, rtol=2e-2
        )
