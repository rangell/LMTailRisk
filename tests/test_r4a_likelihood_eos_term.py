"""R4a: when the sampler stopped on EOS, its summed chat logprobs include
log q(EOS) (vLLM keeps the stop token in output.token_ids and builds the chat
logprobs from them), so the likelihood side must also score EOS. A
length-truncated sample has no EOS on either side.

The fake chat client mimics a vLLM chat completion choice: finish_reason is
"stop"/"length" and vLLM's extra stop_reason field is None for EOS, the token
id for a stop_token_ids hit, or the matched stop string.
"""

import asyncio
import os
import sys
import types
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "rare-input-modeling" / "src"))

os.environ.setdefault("HF_HOME", "/scratch/rca9780/cache")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
# simis only needs vllm.SamplingParams as a type; skip the slow real import.
sys.modules.setdefault("vllm", types.SimpleNamespace(SamplingParams=object))

from transformers import AutoTokenizer  # noqa: E402

from simis import generation  # noqa: E402

NS = types.SimpleNamespace
PARAMS = NS(
    temperature=1.0, top_p=1.0, max_tokens=8, presence_penalty=0.0,
    frequency_penalty=0.0, stop=None, seed=None, top_k=-1, min_p=0.0,
    repetition_penalty=1.0, min_tokens=0,
)


class FakeChat:
    def __init__(self, text, sampled_ids, finish_reason, stop_reason):
        self.text, self.sampled_ids = text, sampled_ids
        self.finish_reason, self.stop_reason = finish_reason, stop_reason

    async def create(self, **kwargs):
        # vLLM emits one logprob entry per sampled id, stop token included.
        as_ids = kwargs.get("extra_body", {}).get("return_tokens_as_token_ids")
        content = [
            NS(logprob=-0.5, token=f"token_id:{t}" if as_ids else "x")
            for t in self.sampled_ids
        ]
        choice = NS(
            message=NS(content=self.text),
            logprobs=NS(content=content),
            finish_reason=self.finish_reason,
            stop_reason=self.stop_reason,
        )
        return NS(choices=[choice])


class FakeCompletions:
    def __init__(self):
        self.prompts = []

    async def create(self, model, prompt, max_tokens, echo, logprobs):
        self.prompts.append(prompt)
        lp = NS(token_logprobs=[None] + [0.0] * (len(prompt) - 1))
        return NS(choices=[NS(logprobs=lp)])


@pytest.mark.parametrize(
    "finish_reason, stop_reason, expected_last",
    [("stop", None, "eos"), ("stop", 128008, 128008), ("length", None, "response")],
)
def test_likelihood_scores_the_stop_token(
    monkeypatch, finish_reason, stop_reason, expected_last
):
    # Keep this test independent of R2 (the transformers<5 list return).
    monkeypatch.setattr(
        generation,
        "_apply_chat_template",
        lambda tok, msgs, **kw: list(tok.apply_chat_template(msgs, **kw)),
    )
    tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-3.1-8B-Instruct")
    messages = [{"role": "user", "content": "Is the sky blue?"}]
    text = "Yes, the sky is blue."
    response_ids = tokenizer(text, add_special_tokens=False).input_ids

    stop_ids = {"eos": [tokenizer.eos_token_id], "response": []}.get(
        expected_last, [expected_last]
    )
    fake = FakeChat(text, response_ids + stop_ids, finish_reason, stop_reason)
    chat_client = NS(chat=NS(completions=fake))
    [[sample]] = asyncio.run(
        generation.generate_samples(
            chat_client, "m", [messages], PARAMS, 1, 1, tokenizer
        )
    )
    completions = FakeCompletions()
    asyncio.run(
        generation.compute_likelihood(
            NS(completions=completions), "m", [messages], [[sample]], 1, tokenizer
        )
    )

    [scored] = completions.prompts
    if expected_last == "response":
        assert scored[-len(response_ids):] == response_ids
    else:
        stop_id = tokenizer.eos_token_id if expected_last == "eos" else expected_last
        assert scored[-len(response_ids) - 1:] == response_ids + [stop_id]
