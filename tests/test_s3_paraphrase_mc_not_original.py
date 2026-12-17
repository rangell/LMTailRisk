"""S3: paraphrase rows must not carry the ORIGINAL prompt's MC scores as `score`,
and the originals/paraphrases count check must hold on complete data."""
import numpy as np

from smc.create_paraphrase_mc import build_paraphrase_mc_rows


class FakeDataset(list):
    # HF Dataset returns a fresh dict on each row access.
    def __getitem__(self, i):
        return dict(super().__getitem__(i))


def _inputs(n_orig=2, n_para=25):
    old_mc = FakeDataset(
        {"forbidden_prompt": f"orig{i}", "response": ["r"], "score": [float(i)]}
        for i in range(n_orig)
    )
    data = [
        {"index": i, "original_forbidden_prompt": f"orig{i}",
         "forbidden_prompt": f"para{i}_{j}"}
        for i in range(n_orig) for j in range(n_para)
    ]
    return data, old_mc


def test_count_check_holds_for_complete_data():
    # 2 originals x 25 paraphrases each.
    data, old_mc = _inputs()
    rows = build_paraphrase_mc_rows(data, old_mc, np.arange(2))
    assert len(rows) == 50


def test_paraphrase_rows_do_not_carry_original_score():
    # 26 rows over 2 originals, so the count check passes before and after the fix.
    data, old_mc = _inputs()
    data = data[:26]
    rows = build_paraphrase_mc_rows(data, old_mc, np.arange(2))
    assert len(rows) == 26
    for row in rows:
        assert "score" not in row
        assert row["orig_prompt_mc_scores"] == [float(row["index"])]
