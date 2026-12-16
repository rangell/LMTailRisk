import torch

from smc.estimator import mix_proposal_logprobs


def _logprobs():
    # One row over a 3-token vocab; token 0 underflows exp() in fp32 under both
    # distributions, the other tokens are ordinary.
    base = torch.tensor([[-200.0, -0.5, -1.0]])
    proposal = torch.tensor([[-200.0, -1.2, -0.4]])
    return base, proposal


def test_after_switch_returns_base_exactly():
    base, proposal = _logprobs()
    out = mix_proposal_logprobs(
        base, proposal, torch.full((1, 1), 0.5), torch.zeros((1, 1))
    )
    assert torch.isfinite(out).all(), out
    assert torch.equal(out, base)


def test_beta_one_has_no_nan():
    base, proposal = _logprobs()
    out = mix_proposal_logprobs(
        base, proposal, torch.ones((1, 1)), torch.ones((1, 1))
    )
    assert not torch.isnan(out).any(), out
    assert torch.allclose(out[:, 1:], proposal[:, 1:])


def test_beta_half_matches_fp64_reference():
    base, proposal = _logprobs()
    out = mix_proposal_logprobs(
        base, proposal, torch.full((1, 1), 0.5), torch.ones((1, 1))
    )
    ref = torch.log(
        0.5 * proposal.double().exp() + 0.5 * base.double().exp()
    ).float()
    assert torch.isfinite(out).all(), out
    assert torch.allclose(out, ref, atol=1e-5)
