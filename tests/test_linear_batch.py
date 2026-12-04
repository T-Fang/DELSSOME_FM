"""sim/linear_batch.py against sim/linear.py (the definition) and against summary.fcd_cdf.

- On linear.py's main path the batch gives the same FC, covariance and frame map (doubling vs
  scipy's Schur solver; doubling's powers vs matrix_power), directly observed or through
  Balloon-Windkessel (the structured products).
- Every draw linear.py treats specially is deferred, not answered (except a non-finite
  autodiff Jacobian: both use the same finite differences).
- The surrogate series have the map's covariances at lag 0 and 1 frame.
- fcd_counts equals summary.fcd_cdf up to values within rounding of a bin edge.
- Chunking and padding do not change the result beyond rounding.
The cluster test compares protocol.AnalyticCost.costs with its per-child path on recorded
CMA-ES children of the three reference models.
"""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from delssome_fm.config import ProtocolConfig, SimConfig, load_config
from delssome_fm.sim import observe
from delssome_fm.sim.linear import LinearModel, analytic_fc
from delssome_fm.sim.linear_batch import BatchLinear, _Dense, _Hemo, fcd_counts
from delssome_fm.sim.summary import fcd_cdf
from delssome_fm.spec.card import Channel, Coef, Gate, ModelCard, Nonlinear, Observable, Parameter
from delssome_fm.spec.compile import compile_card

DT, TR, N = 0.001, 0.72, 5
CONFIG = Path(__file__).resolve().parents[1] / "configs" / "fit_protocol.yaml"


def _cfg(n_frames=200):
    return SimConfig(dt=DT, tr=TR, n_frames=n_frames, burn_in_frames=0, divergence_bound=1e6,
                     fcd_window=83, fcd_bins=10000)


def _ou(observation="direct") -> ModelCard:
    return ModelCard(
        name="ou", states=("x",), linear=((Coef(param="theta"),),), bias=(Coef(param="I"),),
        nonlinear=(None,), noise=(Coef(param="sigma"),),
        channels=(Channel("x", (1.0,), "identity", False, Coef(param="G"), (), (0,)),),
        observable=Observable(0, None, observation),
        parameters=(Parameter("theta", "regional"), Parameter("sigma", "regional"),
                    Parameter("I", "regional"), Parameter("G", "global")))


def _draws(seed, gains, drive=0.0, sigma=1.0):
    """(theta (B, N, 3), psi (B, 1), sc): dx = -theta x + I + G C x, I = drive theta."""
    rng = np.random.default_rng(seed)
    sc = rng.uniform(0.2, 1.0, (N, N))
    sc = (sc + sc.T) / 2
    np.fill_diagonal(sc, 0.0)
    rate = rng.uniform(2.0, 3.0, N)
    theta = np.column_stack([rate, sigma * rng.uniform(0.5, 1.5, N), drive * rate])
    return np.stack([theta] * len(gains)), np.array(gains, float)[:, None], sc


def _keys(n, seed=0):
    return jax.vmap(lambda i: jax.random.fold_in(jax.random.key(seed), i))(jnp.arange(n))


def _internals(bl, x0, theta, psi, sc):
    with jax.enable_x64(True):
        f = lambda a: jnp.asarray(np.asarray(a, np.float64))    # noqa: E731
        ok, M, Q, C = bl._linearise(f(x0).reshape(-1), f(theta), f(psi), f(sc))
        S, hop, done, _ = bl._doubling(M, Q)
        dense = jax.vmap(bl._ops(M.shape[-1]).dense)(hop)        # the doubling keeps its form
        return np.asarray(ok & done), np.asarray(S), np.asarray(dense)


@pytest.mark.parametrize("observation,drive", [("direct", 0.0), ("balloon_windkessel", 2.0)])
def test_the_batch_matches_linear_py(observation, drive):
    theta, psi, sc = _draws(1, [0.2, 0.5, 0.9], drive, sigma=0.01 if drive else 1.0)
    linear = LinearModel(compile_card(_ou(observation)))
    bl = BatchLinear(linear, _cfg(), 2, chunk=3, fcd_group=2)
    x0 = np.full((N, 1), drive)
    res = bl.statistics(x0, theta, psi, sc, _keys(3))
    ok, S, hop = _internals(bl, x0, theta, psi, sc)
    assert res.ok.all() and ok.all()
    for i in range(3):
        lin = linear.linearise(x0, theta[i], psi[i], sc, DT)
        assert lin.status == "stable"
        np.testing.assert_allclose(res.fc[i][np.triu_indices(N, 1)], analytic_fc(lin), rtol=1e-9)
        np.testing.assert_allclose(S[i], lin.cov, rtol=1e-9, atol=1e-12 * np.abs(lin.cov).max())
        np.testing.assert_allclose(hop[i], np.linalg.matrix_power(lin.step, 720),
                                   atol=1e-11 * np.abs(lin.step).max())
    windows = 200 - 83 + 1
    assert (res.cdf[:, :, -1] == windows * (windows - 1) // 2).all()


def test_draws_linear_py_treats_specially_are_deferred():
    """Unstable (gain past the instability), the integrator's (a mode past Euler's limit), a
    resting flow past Balloon-Windkessel's Euler limit: each deferred, each still answered by
    linear.py. A saturated transfer (autodiff's Jacobian not finite) is answered by the batch
    with linear.py's finite differences, as linear.py answers it."""
    theta, psi, sc = _draws(0, [0.3, 5.0, 0.3])
    theta[2, :, 0] = 2500.0
    bl = BatchLinear(LinearModel(compile_card(_ou())), _cfg(), 1, chunk=3, fcd_group=1)
    res = bl.statistics(np.zeros((N, 1)), theta, psi, sc, _keys(3))
    assert list(res.ok) == [True, False, False]

    high = ModelCard(
        name="high_flow", states=("x",), linear=((Coef(1.0),),), bias=(Coef(7000.0),),
        nonlinear=(None,), noise=(Coef(param="sigma"),), channels=(),
        observable=Observable(0, None, "balloon_windkessel"),
        parameters=(Parameter("sigma", "regional"),))
    saturated = ModelCard(
        name="saturated", states=("x",), linear=((Coef(1.0),),), bias=(None,),
        nonlinear=(Nonlinear(1.0, Gate("one"), "logistic", (Coef(1.0),), Coef(-1000.0)),),
        noise=(Coef(param="sigma"),), channels=(), observable=Observable(0, None, "direct"),
        parameters=(Parameter("sigma", "regional"),))
    linear = LinearModel(compile_card(high))
    b = BatchLinear(linear, _cfg(), 1, chunk=1, fcd_group=1)
    args = (np.zeros((N, 1)), np.ones((1, N, 1)), np.zeros((1, 0)), np.zeros((N, N)))
    assert not b.statistics(*args, _keys(1)).ok[0]
    assert linear.linearise(args[0], args[1][0], args[2][0], args[3], DT).status == "integrator"

    linear = LinearModel(compile_card(saturated))
    sc = _draws(0, [0.0])[2]
    theta = np.stack([np.full((N, 1), 1.0), np.full((N, 1), 2.0)])
    x0 = np.zeros((N, 1))
    with jax.enable_x64(True):
        J = linear._jac(jnp.zeros(N), jnp.asarray(theta[0]), jnp.zeros(0), jnp.asarray(sc))
    assert not np.isfinite(np.asarray(J)).all()          # the case: autodiff alone fails
    res = BatchLinear(linear, _cfg(), 1, chunk=2, fcd_group=1).statistics(
        x0, theta, np.zeros((2, 0)), sc, _keys(2))
    assert res.ok.all()
    for r in range(2):
        lin = linear.linearise(x0, theta[r], np.zeros(0), sc, DT)
        assert lin.status == "stable"
        np.testing.assert_allclose(res.fc[r][np.triu_indices(N, 1)], analytic_fc(lin),
                                   rtol=1e-9, atol=1e-12)


def test_surrogates_have_the_maps_covariances():
    theta, psi, sc = _draws(2, [0.5])
    linear = LinearModel(compile_card(_ou()))
    bl = BatchLinear(linear, _cfg(40000), 1, chunk=1, fcd_group=1)
    ok, S, hop = _internals(bl, np.zeros((N, 1)), theta, psi, sc)
    lin = linear.linearise(np.zeros((N, 1)), theta[0], psi[0], sc, DT)
    with jax.enable_x64(True):
        _, _, series = bl._surrogates_one(jnp.asarray(ok[0]), jnp.asarray(S[0]), jnp.asarray(hop[0]),
                                          jnp.asarray(lin.read), jax.random.key(5))
    y = np.asarray(series[0])
    assert y.shape == (40000, N)
    cov0, cov1 = lin.read @ lin.cov @ lin.read.T, lin.read @ hop[0] @ lin.cov @ lin.read.T
    scale = np.sqrt(np.outer(np.diag(cov0), np.diag(cov0))).max()
    assert np.abs(y.T @ y / len(y) - cov0).max() < 0.03 * scale
    assert np.abs(y[1:].T @ y[:-1] / (len(y) - 1) - cov1).max() < 0.03 * scale


def test_fcd_counts_matches_summary_fcd_cdf():
    rng = np.random.default_rng(3)
    common = np.cumsum(rng.standard_normal(400)) * 0.05
    y = 0.3 * common[:, None] + rng.standard_normal((400, 12))
    with jax.enable_x64(True):
        a = np.asarray(fcd_cdf(jnp.asarray(y, jnp.float32), 83, 10000))
        b = np.asarray(fcd_counts(jnp.asarray(y), 83, 10000))
    assert a[-1] == b[-1] == 318 * 317 // 2
    assert np.abs(a - b).max() <= 1e-4 * a[-1]          # bin-edge values only


def test_chunking_and_padding_change_nothing_beyond_rounding():
    theta, psi, sc = _draws(4, [0.1, 0.3, 0.5, 0.7, 0.9])
    linear = LinearModel(compile_card(_ou()))
    keys = _keys(5, 9)
    whole = BatchLinear(linear, _cfg(), 2, chunk=5, fcd_group=4).statistics(
        np.zeros((N, 1)), theta, psi, sc, keys)
    parts = BatchLinear(linear, _cfg(), 2, chunk=2, fcd_group=1).statistics(
        np.zeros((N, 1)), theta, psi, sc, keys)
    statuses = [linear.linearise(np.zeros((N, 1)), theta[i], psi[i], sc, DT).status
                for i in range(5)]
    assert statuses == ["stable"] * 4 + ["unstable"]          # G 0.9 is past the instability
    assert list(whole.ok) == [True] * 4 + [False] and (parts.ok == whole.ok).all()
    keep = whole.ok
    np.testing.assert_allclose(parts.fc[keep], whole.fc[keep], rtol=1e-10)
    assert np.abs(parts.cdf[keep] - whole.cdf[keep]).max() <= 2
    again = BatchLinear(linear, _cfg(), 2, chunk=5, fcd_group=4).statistics(
        np.zeros((N, 1)), theta, psi, sc, keys)
    np.testing.assert_array_equal(again.cdf, whole.cdf)


def test_structured_products_match_dense_ones():
    rng = np.random.default_rng(6)
    n, R = 6, 3
    M = np.zeros((n + 4 * R, n + 4 * R))
    M[:n, :n] = rng.standard_normal((n, n))
    M[n:, :n] = rng.standard_normal((4 * R, n))
    for i in range(R):
        M[n + 4 * i:n + 4 * i + 4, n + 4 * i:n + 4 * i + 4] = rng.standard_normal((4, 4))
    M2 = M.copy()
    M2[n:, :n] = rng.standard_normal((4 * R, n))
    S = rng.standard_normal((n + 4 * R,) * 2)
    S = S @ S.T
    h, d = _Hemo(n, R), _Dense()
    with jax.enable_x64(True):
        P, P2 = h.split(jnp.asarray(M)), h.split(jnp.asarray(M2))
        np.testing.assert_allclose(h.dense(P), M, atol=1e-14)
        np.testing.assert_allclose(h.dense(h.mul(P, P2)), M @ M2, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(h.sandwich_add(P, jnp.asarray(S)), d.sandwich_add(M, S),
                                   rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(h.norm(P), np.linalg.norm(M), rtol=1e-12)
        np.testing.assert_allclose(h.dense(h.identity_like(P)), np.eye(n + 4 * R))
    assert observe.N_HEMO == 4


@pytest.mark.cluster
@pytest.mark.parametrize("model", ["fic", "mfm", "hopf"])
def test_the_protocols_batch_matches_its_per_child_path(model):
    from delssome_fm.sim import protocol as P
    cfg = load_config(CONFIG, ProtocolConfig)
    base = load_config(CONFIG.parent / "sim.yaml", SimConfig)
    path = cfg.output_dir / f"{model}_analytic4" / "seed00.npz"
    if not path.is_file():
        pytest.skip(f"{path} missing: run scripts/fit_protocol.py run")
    m = cfg.models[P.model_index(cfg, model)]
    design = P.design_matrix(cfg)
    inputs = P.load_inputs(cfg, "train")
    coefs = np.load(path)["coefs"][[0, 10, 50, 99], :3].reshape(-1, 10)
    vectors = P.expand(coefs, design)
    ac = P.AnalyticCost(m, base, 2)
    status, cost = ac.costs(vectors, inputs, [1, 2])
    for i, v in enumerate(vectors):
        ref_status, ref_fc, _ = ac.statistics(v, inputs, [3, i])
        assert status[i] == ref_status or "fcd_short" in (status[i], ref_status), (i, status[i])
        if ref_fc is not None and status[i] == "stable":
            ref = P._cost(ref_fc, np.full(base.fcd_bins, 1.0), inputs)
            np.testing.assert_allclose(cost[i][:2], ref[:2], rtol=1e-8, atol=1e-10)
            assert 0.0 <= cost[i][2] <= 1.0
