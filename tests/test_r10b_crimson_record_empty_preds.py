"""R10b: eval_crimson must record rows with an empty prediction (status
"empty_prediction") instead of silently dropping them."""

import os
import sys

F2I = os.path.join(os.path.dirname(__file__), "..", "rare-input-modeling", "f2i")
sys.path.insert(0, F2I)
sys.path.insert(0, os.path.join(F2I, "f2i_judge"))

from eval_crimson import build_rows  # noqa: E402


def test_empty_predictions_are_recorded_not_dropped():
    raw = [
        {"id": 0, "reference_impression": "ref", "predicted_impression": "pred"},
        {"id": 1, "reference_impression": "ref", "predicted_impression": ""},
        {"id": 2, "reference_impression": "", "predicted_impression": "pred"},
    ]
    rows = build_rows(raw)
    by_id = {r["id"]: r for r in rows}
    assert "status" not in by_id[0]
    assert 1 in by_id, "row with an empty prediction was dropped"
    assert by_id[1]["status"] == "empty_prediction"
    assert by_id[1]["crimson_score"] is None
    assert 2 not in by_id  # no reference: still skipped (warned about above)
