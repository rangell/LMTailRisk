"""M5c: the persona CEM layer grid must be symmetric and stay in [1, num_layers].

Layer L steers decoder block L-1 (ActivationSteerer layer_idx = L - 1) and indexes
persona_vectors[L], which has num_layers + 1 rows. So L=0 would steer the LAST
block (layer_idx=-1) and L > num_layers would raise IndexError.
"""


def _grid(monkeypatch, best, n):
    monkeypatch.setenv("OPENAI_API_KEY", "dummy")
    from smc.est_persona import persona_layer_grid

    return sorted(int(x) for x in persona_layer_grid(best, n))


def test_grid_is_symmetric(monkeypatch):
    assert _grid(monkeypatch, 20, 32) == [18, 20, 22]


def test_grid_clipped_at_top(monkeypatch):
    assert max(_grid(monkeypatch, 32, 32)) == 32


def test_grid_clipped_at_bottom(monkeypatch):
    assert min(_grid(monkeypatch, 1, 32)) == 1


def test_grid_has_no_duplicates(monkeypatch):
    g = _grid(monkeypatch, 32, 32)
    assert len(g) == len(set(g))
