"""ops/lookup.py: the point mass a lookup draft leaves in the draft-logits cache.

The row must hold exactly one finite logit, on the proposed token. An all -inf row makes
the rejection sampler reject the draft and resample from an empty residual, which returns
token 0 ('!'): seen as stray '!' in sampled output (never at temperature 0).
"""

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

VOCAB, K, REQS = 201024, 7, 8


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_point_mass_rows(dtype):
    from vllm.models.inkling2.nvidia.ops.lookup import _point_mass_kernel

    g = torch.Generator(device="cuda").manual_seed(0)
    cache = torch.empty(REQS, K, VOCAB, dtype=dtype, device="cuda")
    mapping = torch.arange(REQS, dtype=torch.int32, device="cuda").repeat_interleave(K)
    for trial in range(300):
        cache.normal_(generator=g)
        tokens = torch.randint(0, VOCAB, (REQS, K), device="cuda", generator=g)
        if trial % 3 == 0:  # the ends of the vocabulary and of a block
            tokens[0] = torch.tensor([0, 1, 4095, 4096, VOCAB - 1, VOCAB - 2, 8191])
        used = torch.randint(0, K + 1, (REQS,), dtype=torch.int32, device="cuda", generator=g)
        before = cache.clone()
        _point_mass_kernel[(REQS, K)](
            tokens, tokens.stride(0), used, mapping, K, cache, cache.stride(0),
            cache.stride(1), VOCAB, BLOCK_V=4096, num_warps=4,
        )  # fmt: skip
        taken = torch.arange(K, device="cuda")[None] < used[:, None]
        finite = torch.isfinite(cache)
        assert (finite.sum(-1)[taken] == 1).all(), f"trial {trial}: a row without its token"
        at_token = cache.gather(-1, tokens[..., None])[..., 0]
        assert (at_token[taken] == 0).all()
        assert (cache[~finite] == float("-inf")).all()
        # Positions the lookup did not take keep the drafter's logits.
        assert torch.equal(cache[~taken], before[~taken])
