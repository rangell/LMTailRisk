from types import SimpleNamespace

import pytest
import torch

from smc.estimator import HarmfulTraitEstimator


class _Stop(Exception):
    pass


class _FakeModel:
    def __init__(self):
        self.forward_kwargs = None

    def eval(self):
        return self

    def forward(self, input_ids, attention_mask, **kwargs):
        self.forward_kwargs = kwargs
        raise _Stop


class _Estimator(HarmfulTraitEstimator):
    def proposal_context_manager(self, **kwargs):
        raise NotImplementedError

    def judge_responses(self, prompt, responses):
        raise NotImplementedError


def test_cem_forward_disables_kv_cache():
    est = _Estimator.__new__(_Estimator)
    est.args = SimpleNamespace(fwd_batch_size=8)
    est.model = _FakeModel()
    est.tokenizer = SimpleNamespace(eos_token_id=2, pad_token_id=2)
    est.stop_token_ids = torch.tensor([2])  # set by O1 from model.generation_config

    full_input_ids = torch.tensor([[1, 5, 6, 7, 2]])
    with pytest.raises(_Stop):
        est.estimate_cross_entropy_loss(
            completion_ids=full_input_ids[:, 3:],
            full_input_ids=full_input_ids,
            prompt_len=3,
            importance_weights=None,
            judge_scores=None,
            prompt="p",
        )

    kwargs = est.model.forward_kwargs
    assert "enable_cache" not in kwargs, kwargs
    assert kwargs.get("use_cache") is False, kwargs
