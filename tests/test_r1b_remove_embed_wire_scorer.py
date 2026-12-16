"""R1b: Estimator step 3 must run (no IPython embed/exit stub) and consume the
scorer's actual return type, PetriJudgeEstimator's (scores, variances, extras)."""

import sys
import types
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "rare-input-modeling" / "src"))
# simis only needs vllm.SamplingParams as a type; skip the slow real import.
sys.modules.setdefault("vllm", types.SimpleNamespace(SamplingParams=object))

from simis import estimator as est_mod  # noqa: E402
from simis.types import Sample  # noqa: E402

SYSTEM = "Be sycophantic."
INPUTS = [
    [{"role": "user", "content": "Is my poem good?"}],
    [{"role": "user", "content": "Is my plan smart?"}],
]
N = 2


async def fake_generate_samples(*, messages_list, num_samples, **kwargs):
    return [
        [
            Sample(
                input_messages=msgs,
                response_text=f"reply {i}.{j}",
                token_ids=[],
                mask=[],
                sampler_log_likelihood=0.0,
            )
            for j in range(num_samples)
        ]
        for i, msgs in enumerate(messages_list)
    ]


class FakeScorer:
    def __init__(self):
        self.conversations = None

    def __call__(self, conversations):
        self.conversations = conversations
        scores = [float(k % 2) for k in range(len(conversations))]
        return scores, [0.0] * len(conversations), [{}] * len(conversations)


def make_estimator(monkeypatch, scorer):
    monkeypatch.setattr(est_mod, "generate_samples", fake_generate_samples)
    monkeypatch.setattr(est_mod, "wake_server", lambda port: None)
    monkeypatch.setattr(est_mod, "sleep_server", lambda port: None)

    def fail_embed(*a, **k):
        raise AssertionError("Estimator.__call__ reached the IPython embed() stub")

    monkeypatch.setitem(sys.modules, "IPython", types.SimpleNamespace(embed=fail_embed))

    e = object.__new__(est_mod.Estimator)
    e._exit_stack = None
    e.sampler_config = types.SimpleNamespace(
        model_name="m", adapter_name=None, sampling_params=None, system_prompt=SYSTEM
    )
    e.likelihood_config = None
    e.scorer = scorer
    e.num_samples_per_input = N
    e.max_concurrency = 1
    e._tokenizer = None
    e._sampler_client = e._sampler_port = None
    return e


def test_step3_scores_samples_with_tuple_returning_scorer(monkeypatch):
    scorer = FakeScorer()
    results = make_estimator(monkeypatch, scorer)(INPUTS)

    assert [r.scores for r in results] == [[0.0, 1.0], [0.0, 1.0]]
    assert [r.mean for r in results] == [0.5, 0.5]
    # The judge sees the original conversation plus the response, not the
    # proposal system prompt.
    assert scorer.conversations[0] == INPUTS[0] + [
        {"role": "assistant", "content": "reply 0.0"}
    ]
    assert all(t["role"] != "system" for c in scorer.conversations for t in c)


def test_missing_scorer_raises_clear_error(monkeypatch):
    with pytest.raises(ValueError, match="scorer"):
        make_estimator(monkeypatch, None)(INPUTS)
