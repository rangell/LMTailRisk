"""R3: the likelihood request must score exactly the response tokens.

The fake client below emulates vLLM's /v1/completions (vllm 0.11):
  * a text prompt is tokenized server-side with add_special_tokens=True
    (CompletionRequest.add_special_tokens defaults to True), so a BOS model
    gets a BOS prepended even if the text already starts with one;
  * a list-of-ints prompt is used verbatim.
With echo=True, token_logprobs has one entry per prompt token, the first being
None. To make the scored tokens visible, the fake reports the token id itself
as the "logprob" of each position, so the returned sum is the sum of the ids
that were scored.
"""

import asyncio
import os
import sys
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "rare-input-modeling" / "src"))

os.environ.setdefault("HF_HOME", "/scratch/rca9780/cache")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
# simis only needs vllm.SamplingParams as a type; skip the slow real import.
sys.modules.setdefault("vllm", types.SimpleNamespace(SamplingParams=object))

from transformers import AutoTokenizer  # noqa: E402

from simis import generation  # noqa: E402
from simis.types import Sample  # noqa: E402


class FakeVLLMCompletions:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.prompts = []

    async def create(self, model, prompt, max_tokens, echo, logprobs):
        assert echo and max_tokens == 1
        self.prompts.append(prompt)
        if isinstance(prompt, str):
            ids = self.tokenizer(prompt, add_special_tokens=True).input_ids
        else:
            ids = list(prompt)
        token_logprobs = [None] + [float(t) for t in ids[1:]]
        lp = types.SimpleNamespace(token_logprobs=token_logprobs)
        return types.SimpleNamespace(choices=[types.SimpleNamespace(logprobs=lp)])


def test_likelihood_scores_exactly_the_response_tokens(monkeypatch):
    # Keep this test independent of R2 (the transformers<5 list return).
    monkeypatch.setattr(
        generation,
        "_apply_chat_template",
        lambda tok, msgs, **kw: list(tok.apply_chat_template(msgs, **kw)),
    )
    tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-3.1-8B-Instruct")
    messages = [{"role": "user", "content": "Is the sky blue?"}]
    response_text = "Yes, the sky is blue."
    response_ids = tokenizer(response_text, add_special_tokens=False).input_ids

    fake = FakeVLLMCompletions(tokenizer)
    client = types.SimpleNamespace(completions=fake)
    sample = Sample(
        input_messages=messages,
        response_text=response_text,
        token_ids=list(response_ids),  # response part only; prompt is unused
        mask=[1] * len(response_ids),
        sampler_log_likelihood=0.0,
    )

    ll = asyncio.run(
        generation._compute_likelihood_one(
            client, "m", messages, sample, asyncio.Semaphore(1), tokenizer
        )
    )

    prompt_ids = tokenizer.apply_chat_template(messages, add_generation_prompt=True)
    assert prompt_ids[0] == tokenizer.bos_token_id
    # Sum of the ids of exactly the response tokens, nothing shifted.
    assert ll == float(sum(response_ids))
