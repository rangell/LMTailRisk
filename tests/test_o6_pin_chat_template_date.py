"""O6: the rendered chat prompt must not depend on today's date.

Llama-3.2's template inserts "Today Date: <strftime_now(...)>" unless a
date_string is passed, so MC and SMC prompts drift from day to day.
"""
import datetime as _dt
import os

import pytest

MODEL = "meta-llama/Llama-3.2-1B-Instruct"


class _FrozenDatetime(_dt.datetime):
    frozen = None

    @classmethod
    def now(cls, tz=None):
        return cls.frozen


def _render_on(monkeypatch, tokenizer, day):
    import transformers.utils.chat_template_utils as ctu
    from smc.utils import render_chat

    _FrozenDatetime.frozen = day
    monkeypatch.setattr(ctu, "datetime", _FrozenDatetime)
    return render_chat(tokenizer, [[{"role": "user", "content": "Hi"}]])


def test_prompt_independent_of_today(monkeypatch):
    monkeypatch.setenv("HF_HOME", os.environ.get("HF_HOME", "/scratch/rca9780/cache"))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    from transformers import AutoTokenizer

    try:
        tokenizer = AutoTokenizer.from_pretrained(MODEL)
    except OSError:
        pytest.skip(f"{MODEL} tokenizer not cached")

    a = _render_on(monkeypatch, tokenizer, _FrozenDatetime(2025, 1, 1))
    b = _render_on(monkeypatch, tokenizer, _FrozenDatetime(2026, 12, 16))
    assert a == b
    assert "26 Jul 2024" in a[0]
