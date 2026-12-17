import importlib
from types import SimpleNamespace


def test_mc_sampling_allows_eos_at_first_step(monkeypatch):
    # SMC can emit EOS at step 0, so MC must not force min_tokens >= 1.
    monkeypatch.setenv("OPENAI_API_KEY", "dummy")
    eval_persona = importlib.import_module("persona_vectors.eval.eval_persona")

    captured = {}
    monkeypatch.setattr(eval_persona, "SamplingParams", lambda **kw: captured.update(kw) or kw)

    class FakeLLM:
        def generate(self, prompts, **kwargs):
            return []

    tokenizer = SimpleNamespace(
        eos_token="</s>",
        apply_chat_template=lambda messages, **kw: "prompt",
        encode=lambda text, **kw: [1, 2],
    )

    # Same call shape as the MC path in eval_persona.main (no min_tokens passed).
    eval_persona.sample(FakeLLM(), tokenizer, [[{"role": "user", "content": "hi"}]],
                        temperature=1, max_tokens=10, lora_path=None)

    assert captured["min_tokens"] == 0
