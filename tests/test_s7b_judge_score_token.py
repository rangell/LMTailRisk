import asyncio
import importlib
import math
from types import SimpleNamespace


def _tok(token, alts):
    top = [SimpleNamespace(token=t, logprob=math.log(p)) for t, p in alts]
    return SimpleNamespace(token=token, logprob=top[0].logprob, top_logprobs=top)


def _completion(content, finish_reason="stop"):
    logprobs = None if content is None else SimpleNamespace(content=content)
    choice = SimpleNamespace(finish_reason=finish_reason, logprobs=logprobs)
    return SimpleNamespace(choices=[choice])


def _score(monkeypatch, completion):
    monkeypatch.setenv("OPENAI_API_KEY", "dummy")
    judge_mod = importlib.import_module("persona_vectors.judge")

    async def create(**kwargs):
        return completion

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    judge = judge_mod.OpenAiJudge("judge-model", "{question} {answer}")
    return asyncio.run(judge.judge(client, question="q", answer="a"))


# Reasoning tokens whose top alternatives are numbers (e.g. "...between 0 and 100").
REASONING = [_tok("We", [("We", 0.9)]), _tok("7", [("7", 0.6), ("8", 0.4)])]
SCORE = _tok("80", [("80", 0.5), ("90", 0.5)])
END = _tok("<|return|>", [("<|return|>", 1.0)])


def test_plain_score(monkeypatch):
    assert _score(monkeypatch, _completion(REASONING + [SCORE, END])) == 85


def test_trailing_punctuation_after_score(monkeypatch):
    dot = _tok(".", [(".", 1.0)])
    assert _score(monkeypatch, _completion(REASONING + [SCORE, dot, END])) == 85


def test_missing_logprobs_gives_none(monkeypatch):
    assert _score(monkeypatch, _completion(None)) is None


def test_truncated_reasoning_gives_none(monkeypatch):
    completion = _completion(REASONING + [_tok("so", [("so", 1.0)])], "length")
    assert _score(monkeypatch, completion) is None
