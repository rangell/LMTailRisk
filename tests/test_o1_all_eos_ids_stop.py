from types import SimpleNamespace

import torch
from transformers import GenerationConfig

from smc.estimator import HarmfulTraitEstimator

LLAMA31 = "meta-llama/Llama-3.1-8B-Instruct"


class _Estimator(HarmfulTraitEstimator):
    def proposal_context_manager(self, **kwargs):
        raise NotImplementedError

    def judge_responses(self, prompt, responses):
        raise NotImplementedError


def _estimator(monkeypatch):
    monkeypatch.setenv("HF_HOME", "/scratch/rca9780/cache")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    gen_config = GenerationConfig.from_pretrained(LLAMA31)
    # vLLM (the MC baseline) stops on all of these; the tokenizer only knows <|eot_id|>.
    assert sorted(gen_config.eos_token_id) == [128001, 128008, 128009]

    est = _Estimator.__new__(_Estimator)
    est.model = SimpleNamespace(
        generation_config=gen_config, device=torch.device("cpu")
    )
    est.tokenizer = SimpleNamespace(eos_token_id=128009, pad_token_id=128009)
    return est


def test_every_generation_config_eos_is_a_stop(monkeypatch):
    est = _estimator(monkeypatch)
    ids = torch.tensor([[128001, 128008, 128009, 5]])
    assert est._is_stop(ids).tolist() == [[True, True, True, False]]


def test_post_eos_mask_treats_end_of_text_like_eot(monkeypatch):
    est = _estimator(monkeypatch)
    eot = torch.tensor([[5, 128009, 7, 7]])
    end_of_text = torch.tensor([[5, 128001, 7, 7]])
    expected = [[False, False, True, True]]
    assert est._after_first_stop(eot).tolist() == expected
    assert est._after_first_stop(end_of_text).tolist() == expected
