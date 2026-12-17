import asyncio
import importlib
from types import SimpleNamespace


def test_logprob_probs_gives_up_on_persistent_error(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "dummy")
    judge_mod = importlib.import_module("persona_vectors.judge")

    real_sleep = asyncio.sleep

    async def no_sleep(*args, **kwargs):
        pass

    # Make the retry backoff instant so the test is fast.
    monkeypatch.setattr(asyncio, "sleep", no_sleep)

    calls = []

    async def create(**kwargs):
        calls.append(kwargs)
        await real_sleep(0)  # yield to the event loop so wait_for can time out
        raise TimeoutError("request always times out")

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    judge = judge_mod.OpenAiJudge("judge-model", "{question} {answer}")
    messages = [dict(role="user", content="hi")]

    result = asyncio.run(asyncio.wait_for(judge.logprob_probs(client, messages), timeout=2))

    assert result == {}
    assert 1 < len(calls) <= 10
