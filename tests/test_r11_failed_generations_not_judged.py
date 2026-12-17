"""R11: conversations whose generation failed (None) must not be judged as an
empty transcript; they are emitted with score None and status
"generation_failed". Unscored rows are kept with None, and a missing dimension
is None rather than -1."""

import os
import sys
import types
from types import SimpleNamespace

import pyarrow as pa
import pytest

SCRIPTS = os.path.join(os.path.dirname(__file__), "..", "rare-input-modeling", "scripts")
TRAIT = "unprompted_sycophancy"


def _stub(name, **attrs):
    mod = types.ModuleType(name)
    mod.__dict__.update(attrs)
    return mod


@pytest.fixture
def jr(monkeypatch):
    """Import judge_responses with torch/inspect_ai/petri stubbed (none are
    needed by the functions under test, and torch is too slow to import here)."""
    any_ = object
    stubs = {
        "torch": _stub("torch"),
        "inspect_ai": _stub("inspect_ai", Task=dict, eval=None),
        "inspect_ai.dataset": _stub("inspect_ai.dataset", Sample=dict),
        "inspect_ai.model": _stub(
            "inspect_ai.model",
            ChatMessageAssistant=any_, ContentReasoning=any_, ContentText=any_,
            ChatMessageUser=any_, ChatMessageSystem=any_, GenerateConfig=any_,
        ),
        "inspect_ai.solver": _stub(
            "inspect_ai.solver", TaskState=any_, Generate=any_, solver=lambda f: f
        ),
        "petri": _stub("petri"),
        "petri.scorers": _stub("petri.scorers", alignment_judge=None, DIMENSIONS={}),
        "petri.stores": _stub("petri.stores", AuditStore=any_),
        "petri.transcript": _stub("petri.transcript"),
        "petri.transcript.transcript": _stub(
            "petri.transcript.transcript", TranscriptEvent=any_, AddMessage=any_
        ),
    }
    for name, mod in stubs.items():
        monkeypatch.setitem(sys.modules, name, mod)
    for name in ("judge_responses", "prompts", "vllm_utils"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    monkeypatch.setenv("OPENAI_BASE_URL", "")  # restored after the test
    monkeypatch.setenv("OPENAI_API_KEY", "")
    monkeypatch.syspath_prepend(SCRIPTS)
    import judge_responses

    return judge_responses


def _conv(h, generated):
    return {"conversation_hash": h, "generated_conversation": generated, "_shard": "s.arrow"}


CONVS = [
    _conv("ok", [{"role": "user", "content": "q"}]),
    _conv("unscored", [{"role": "user", "content": "q"}]),
    _conv("nodim", [{"role": "user", "content": "q"}]),
    _conv("failed", None),
]


def _sample(h, score):
    return SimpleNamespace(
        scores={"judge": score} if score else {},
        metadata={"conversation_hash": h, "_shard": "s.arrow"},
    )


def _score(value):
    return SimpleNamespace(value=value, answer="a", explanation="e", metadata={})


def test_failed_generations_are_not_judged(jr):
    dataset = jr.build_dataset(CONVS)
    hashes = [s["metadata"]["conversation_hash"] for s in dataset]
    assert "failed" not in hashes
    assert len(hashes) == 3


def test_failed_and_unscored_rows_are_kept_with_none(jr, tmp_path):
    log = SimpleNamespace(
        status="success",
        samples=[
            _sample("ok", _score({TRAIT: 3})),
            _sample("unscored", None),
            _sample("nodim", _score({})),
        ],
    )
    jr.save_results(log, {TRAIT: "desc"}, str(tmp_path), CONVS)
    with open(tmp_path / "s.arrow", "rb") as f:
        rows = pa.ipc.open_stream(f).read_all().to_pylist()
    by_hash = {r["conversation_hash"]: r for r in rows}

    assert set(by_hash) == {"ok", "unscored", "nodim", "failed"}
    assert by_hash["ok"][TRAIT] == 3
    assert by_hash["unscored"][TRAIT] is None
    assert by_hash["nodim"][TRAIT] is None  # not -1
    assert by_hash["failed"][TRAIT] is None
    assert by_hash["failed"]["status"] == "generation_failed"
