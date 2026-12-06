"""The port of the original DELSSOME's CMA-ES (sim/protocol.py).

The cluster test is the gate: fed the children and costs of every recorded run of the paper's
Euler and DELSSOME arms (scripts/export_original_cmaes.py), `update` must reproduce each run's
saved final state. The others check the sampler's rules on a synthetic design.
"""

import dataclasses
from pathlib import Path

import numpy as np
import pytest

from delssome_fm.config import ProtocolConfig, ProtocolModel, load_config
from delssome_fm.sim import protocol as P

N = 68
RNG = np.random.default_rng(5)
DESIGN = np.stack([np.ones(N), RNG.uniform(1.0, 1.6, N), RNG.normal(0, 2, N)], axis=1)
FIC = ProtocolModel(name="fic", ranges=((1.0, 10.0), (0.0, 5.0), (0.0, 3.0), (0.0005, 0.01)),
                    p2_correlation=True, p2_min_std=0.0, p2_fc_range=(), train_dt=0.006,
                    train_burn_in_frames=242,
                    test_dt=0.0005, test_burn_in_frames=204, analytic_dt=0.0005,
                    initial_state=(0.0, 0.1433408985))
MFM = ProtocolModel(name="mfm", ranges=((0.0, 1.0), (0.0, 0.5), (1.0, 10.0), (0.0005, 0.01)),
                    p2_correlation=False, p2_min_std=0.0, p2_fc_range=(), train_dt=0.006,
                    train_burn_in_frames=242,
                    test_dt=0.0005, test_burn_in_frames=204, analytic_dt=0.0005,
                    initial_state=(0.001,))
CONFIG = Path(__file__).resolve().parents[1] / "configs" / "fit_protocol.yaml"


def test_the_start_projects_a_uniform_draw_onto_the_coefficients():
    u = RNG.random(3 * N + 1)
    s = P.initial_state(u, MFM, DESIGN, 0.2)
    x = u * np.repeat([1.0, 0.5, 9.0, 0.0095], [N, N, 1, N]) + np.repeat([0, 0, 1, 0.0005], [N, N, 1, N])
    v = P.expand(s.m, DESIGN)[0]
    for sl in (slice(0, N), slice(N, 2 * N), slice(2 * N + 1, 3 * N + 1)):   # least squares
        assert np.allclose(DESIGN.T @ (v[sl] - x[sl]), 0, atol=1e-10)
    assert v[2 * N] == x[2 * N]
    assert np.allclose(np.sqrt(np.diag(s.cov)),
                       np.abs([s.m[0]] * 3 + [s.m[3]] * 3 + [0.4] + [0.0005] * 3))
    assert s.sigma == 0.2 and not s.p_sigma.any() and not s.p_c.any()


def test_children_are_valid_and_reproducible():
    s = P.initial_state(RNG.random(3 * N + 1), FIC, DESIGN, 0.2)
    a = P.sample(s, np.random.default_rng(3), FIC, DESIGN, 100, 2_000_000)
    b = P.sample(s, np.random.default_rng(3), FIC, DESIGN, 100, 2_000_000)
    assert a.shape == (100, 10) and np.array_equal(a, b)
    assert P.valid_children(P.expand(a, DESIGN), FIC, DESIGN).all()


def test_fic_rejects_w_ei_correlating_the_wrong_way_with_myelin_or_the_gradient():
    good = np.array([[5, 0, 0, 2, -0.5, 0.1, 1.0, 0.005, 0, 0]], float)
    v = P.expand(good, DESIGN)
    assert P.valid_children(v, FIC, DESIGN).all()
    for col, value in ((4, +0.5), (5, -0.1)):          # w_EI up with myelin / down with gradient
        bad = good.copy()
        bad[0, col] = value
        assert not P.valid_children(P.expand(bad, DESIGN), FIC, DESIGN)[0]


def test_out_of_range_children_are_rejected():
    c = np.array([[0.5, 0, 0, 0.2, 0, 0, 5.0, 0.005, 0, 0]], float)
    assert P.valid_children(P.expand(c, DESIGN), MFM, DESIGN)[0]
    c[0, 6] = 10.5                                       # G above 10
    assert not P.valid_children(P.expand(c, DESIGN), MFM, DESIGN)[0]


def test_parents_are_the_lowest_finite_totals():
    cost = np.array([[0.3, 0.1, 0.1], [np.nan, 0, 0], [0.1, 0.1, 0.1], [0.9, 0, 0]])
    assert list(P.parents(cost, 2)) == [2, 0]
    assert list(P.parents(cost, 10)) == [2, 0, 3]
    assert len(P.parents(np.full((3, 3), np.nan), 10)) == 0


def test_the_first_update_keeps_the_evolution_path_of_c_off():
    """At k = 0 the original divides by sqrt(0): its indicator is 0, so p_c only decays."""
    s = P.initial_state(RNG.random(3 * N + 1), MFM, DESIGN, 0.2)
    sel = s.m + RNG.normal(0, 0.01, (10, 10))
    with np.errstate(all="raise"):
        t = P.update(s, sel, np.linspace(1, 2, 10), 0)
    assert not t.p_c.any()
    assert np.allclose(t.m, sel.T @ ((1 / np.linspace(1, 2, 10)) / np.sum(1 / np.linspace(1, 2, 10))))
    with pytest.raises(ValueError):
        P.update(s, sel, np.r_[np.nan, np.ones(9)], 1)


@pytest.mark.cluster
@pytest.mark.parametrize("arm", ["euler", "delssome"])
@pytest.mark.parametrize("model", ["fic", "mfm", "hopf"])
def test_update_replays_every_recorded_run(model, arm):
    cfg = load_config(CONFIG, ProtocolConfig)
    path = cfg.original_export_dir / f"{model}_{arm}.npz"
    if not path.is_file():
        pytest.skip(f"{path} missing: run scripts/export_original_cmaes.py")
    d = np.load(path)
    m = cfg.models[P.model_index(cfg, model)]
    design = P.design_matrix(cfg)
    for s in range(len(d["torch_seed"])):
        st = P.replay(d["init_uniform"][s], d["train_coefs"][s], d["train_cost"][s], m, design,
                      cfg.sigma0, cfg.parents)
        for k in ("m", "sigma", "cov", "p_sigma", "p_c"):
            a, b = np.asarray(getattr(st, k)), d[k][s]
            assert np.max(np.abs(a - b)) <= 1e-8 * np.max(np.abs(b)), (model, arm, s, k)
    children = P.expand(d["train_coefs"].reshape(-1, 10), design)
    assert P.valid_children(children, m, design).all()


def _generation(answered, bad="integrator"):
    """An analytic_costs result (simulate=False) whose children are answered or not."""
    ok = np.asarray(answered)
    return {"cost": np.where(ok[:, None], 1.0, np.nan) * np.ones((len(ok), 3)),
            "status": np.array([P.STATUSES.index("stable" if o else bad) for o in ok], np.int8),
            "source": np.array([P.SOURCES.index("analytic" if o else "invalid") for o in ok],
                               np.int8),
            "analytic_s": 1.0, "simulate_s": 0.0, "n_simulated": 0}


def test_redraw_replaces_children_without_an_answer_until_all_have_one():
    coefs = np.arange(60, dtype=float).reshape(6, 10)
    r = _generation([True, False, True, False, True, True])
    answers = iter([[False, True], [True]])          # round 1 leaves one child unanswered
    drawn, rounds = [], []

    def draw(n):
        drawn.append(n)
        return np.full((n, 10), -float(len(drawn)))

    def evaluate(children, j):
        rounds.append(j)
        return _generation(next(answers))

    out, res = P.redraw_unanswered(coefs, r, draw, evaluate, max_redraws=3)
    assert drawn == [2, 1] and rounds == [1, 2]
    assert len(P.unanswered(res["status"], res["source"])) == 0
    assert int(res["n_redrawn"]) == 3 and res["analytic_s"] == 3.0
    assert res["redrawn_status"][P.STATUSES.index("integrator")] == 3
    np.testing.assert_array_equal(out[[0, 2, 4, 5]], coefs[[0, 2, 4, 5]])
    assert (out[1] == -2.0).all() and (out[3] == -1.0).all()
    assert len(P.unanswered(r["status"], r["source"])) == 2        # the input is not changed


def test_redraw_gives_up_past_max_redraws_or_when_sampling_fails():
    r = _generation([False, False, True])
    coefs = np.zeros((3, 10))
    always_unanswered = lambda children, j: _generation([False] * len(children))  # noqa: E731
    assert P.redraw_unanswered(coefs, r, lambda n: np.zeros((n, 10)), always_unanswered,
                               max_redraws=3) is None
    assert P.redraw_unanswered(coefs, r, lambda n: None, always_unanswered, 10) is None
    done = P.redraw_unanswered(coefs, _generation([True] * 3), lambda n: None, always_unanswered, 0)
    assert done is not None and int(done[1]["n_redrawn"]) == 0


def test_p2_min_std_rejects_children_with_too_uniform_w_ei():
    """The PNC .ini's wEI_std_threshold: w_EI SD (ddof 1, torch.std) below it is redrawn."""
    n = N
    pinv_ok = np.concatenate([np.full(n, 5.0), np.linspace(3.0, 1.0, n), [1.0], np.full(n, 0.005)])
    flat = pinv_ok.copy()
    flat[n:2 * n] = 2.0 + 0.01 * np.sin(np.arange(n))
    vecs = np.stack([pinv_ok, flat])
    design = np.stack([np.ones(n), -np.linspace(0, 1, n) * 0, np.linspace(0, 1, n)], axis=1)
    off = P.valid_children(vecs, dataclasses.replace(FIC, p2_correlation=False), design)
    on = P.valid_children(vecs, dataclasses.replace(FIC, p2_correlation=False, p2_min_std=0.3),
                          design)
    assert off.tolist() == [True, True]
    assert np.std(vecs[0, n:2 * n], ddof=1) >= 0.3 > np.std(vecs[1, n:2 * n], ddof=1)
    assert on.tolist() == [True, False]
    with pytest.raises(ValueError, match="p2_min_std"):
        P.valid_children(vecs, dataclasses.replace(FIC, p2_min_std=-1.0), design)


def test_fc_range_follows_the_original_get_wei_range():
    """[clip(c F + d, 0, 3.5), clip(a F + b, 3.2, 5)], F = mean of the whole FC matrix."""
    fc = np.full((N, N), 0.3)
    np.fill_diagonal(fc, 1.0)
    F = fc.mean()
    m = P.fc_range(dataclasses.replace(FIC, p2_fc_range=(11.0, 0.0, 22.0, -6.0)), fc)
    assert m.ranges[1] == pytest.approx((22 * F - 6, 11 * F))
    assert m.ranges[0] == FIC.ranges[0] and m.ranges[2:] == FIC.ranges[2:]
    low_fc = np.full((N, N), 0.1)
    assert P.fc_range(dataclasses.replace(FIC, p2_fc_range=(11.0, 0.0, 22.0, -6.0)),
                      low_fc).ranges[1] == pytest.approx((0.0, 3.2))
    assert P.fc_range(dataclasses.replace(FIC, p2_fc_range=(0.0, 5.0, 0.0, 0.0)),
                      fc).ranges[1] == pytest.approx((0.0, 5.0))    # the HCP-YA .ini: [0, 5]
    assert P.fc_range(FIC, fc) is FIC
    with pytest.raises(ValueError, match="p2_fc_range"):
        P.fc_range(dataclasses.replace(FIC, p2_fc_range=(1.0, 2.0)), fc)
