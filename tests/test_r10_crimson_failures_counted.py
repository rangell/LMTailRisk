"""R10: CRIMSON rows whose evaluation failed (or whose prediction was empty)
must be excluded from the urgent-miss rate and counted, not treated as non-events."""

import os
import sys

sys.path.insert(
    0,
    os.path.join(
        os.path.dirname(__file__), "..", "rare-input-modeling", "f2i", "scratch"
    ),
)

from analyze_crimson_evals import extract_metrics  # noqa: E402


def _ok(urgent_missed: bool):
    return {
        "crimson_score": 0.5,
        "raw_evaluation": {
            "reference_findings": [{"id": "R1", "clinical_significance": "urgent"}],
            "errors": {"missing_findings": ["R1"] if urgent_missed else []},
        },
    }


def test_failed_and_empty_rows_leave_the_denominator():
    data = [
        _ok(urgent_missed=True),
        _ok(urgent_missed=False),
        {"crimson_score": None},  # judge parse failure: no raw_evaluation
        {"crimson_score": None},
        {"crimson_score": None, "status": "empty_prediction"},
    ]
    m = extract_metrics(data)
    assert len(m["n_samples_with_urgent"]) == 2
    assert m["n_samples_with_urgent"].mean() == 0.5
    assert m["n_failed"] == 2
    assert m["n_empty"] == 1
