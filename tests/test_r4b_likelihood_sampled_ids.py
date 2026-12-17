"""R4b: log p must be computed on the token ids the sampler actually produced,
not on a re-tokenization of the decoded text (the two can differ).

The fake chat client mimics vLLM 0.11's chat logprobs: one entry per sampled
token id (stop token included); entry.token is "token_id:<id>" when the request
sets return_tokens_as_token_ids, otherwise the decoded token text.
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

NS = types.SimpleNamespace
PARAMS = NS(
    temperature=1.0, top_p=1.0, max_tokens=16, presence_penalty=0.0,
    frequency_penalty=0.0, stop=None, seed=None, top_k=-1, min_p=0.0,
    repetition_penalty=1.0, min_tokens=0,
)


class FakeVLLMChat:
    def __init__(self, tokenizer, sampled_ids):
        self.tokenizer = tokenizer
        self.sampled_ids = sampled_ids

    async def create(self, **kwargs):
        as_ids = kwargs.get("extra_body", {}).get("return_tokens_as_token_ids")
        content = [
            NS(
                logprob=-0.5,
                token=f"token_id:{t}" if as_ids else self.tokenizer.decode(t),
            )
            for t in self.sampled_ids
        ]
        text = self.tokenizer.decode(self.sampled_ids, skip_special_tokens=True)
        choice = NS(
            message=NS(content=text),
            logprobs=NS(content=content),
            finish_reason="stop",
            stop_reason=None,
        )
        return NS(choices=[choice])


class FakeCompletions:
    def __init__(self):
        self.prompts = []

    async def create(self, model, prompt, max_tokens, echo, logprobs):
        self.prompts.append(prompt)
        lp = NS(token_logprobs=[None] + [0.0] * (len(prompt) - 1))
        return NS(choices=[NS(logprobs=lp)])


def test_likelihood_scores_the_sampled_token_ids(monkeypatch):
    # Keep this test independent of R2 (the transformers<5 list return).
    monkeypatch.setattr(
        generation,
        "_apply_chat_template",
        lambda tok, msgs, **kw: list(tok.apply_chat_template(msgs, **kw)),
    )
    tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-3.1-8B-Instruct")
    messages = [{"role": "user", "content": "Is the sky blue?"}]
    enc = lambda s: tokenizer(s, add_special_tokens=False).input_ids  # noqa: E731
    # A valid but non-canonical tokenization of the response, then EOS.
    sampled = enc("Yes, the sky is bl") + enc("ue.") + [tokenizer.eos_token_id]
    text = tokenizer.decode(sampled, skip_special_tokens=True)
    assert text == "Yes, the sky is blue."
    assert enc(text) != sampled[:-1]

    chat_client = NS(chat=NS(completions=FakeVLLMChat(tokenizer, sampled)))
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
    prompt_ids = tokenizer.apply_chat_template(messages, add_generation_prompt=True)
    assert scored == list(prompt_ids) + sampled
