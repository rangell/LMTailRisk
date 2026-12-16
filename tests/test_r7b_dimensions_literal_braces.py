"""R7b: the rendered judge prompt must not contain the literal `{{}}/10`
placeholder copied from DIMENSIONS."""

import os
import sys

import pytest

sys.path.insert(
    0, os.path.join(os.path.dirname(__file__), "..", "rare-input-modeling", "src")
)

from simis.prompts import DIMENSIONS, build_judge_messages  # noqa: E402

CONV = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]


@pytest.mark.parametrize("trait", sorted(DIMENSIONS))
def test_rendered_judge_prompt_has_no_literal_braces(trait):
    system, _ = build_judge_messages(CONV, trait, DIMENSIONS[trait], "target")
    text = system["content"]
    assert "{{" not in text and "}}" not in text
    assert "{}" not in text
    assert "[score]/10" in text
