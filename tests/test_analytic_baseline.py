"""train/analytic_baseline.py on the tiny analytic store: covered rows, the FC moments'
definition, and per-row metrics that vanish where the baseline is the simulation itself."""

import shutil

import numpy as np
import pytest

pytest.importorskip("torch")

from delssome_fm.train.analytic import (MOMENTS, REGIONAL, STATUS_CODE,  # noqa: E402
                                        moment_models, pack_regional, pack_stable,
                                        regional_models, write_chunk)
from delssome_fm.train.analytic_baseline import (covered_rows, fc_moments_of,  # noqa: E402
                                                 finite_rows, invalid_rows, row_metrics,
                                                 surrogate_fc_moments)
from delssome_fm.train.evaluate import summarise_rows  # noqa: E402
from delssome_fm.train.pack import transform_fc_moments  # noqa: E402

ROW_METRICS_KEYS = {"regional", "pairwise", "fcd", "fc_moments", "sse_pairwise", "sum_pairwise",
                    "sumsq_pairwise", "corr", "mean", "ks", "coupled", "model"}


@pytest.fixture
def store(tiny_analytic_store, tmp_path):
    cfg, corpus_cfg, sim_cfg = tiny_analytic_store
    store = tmp_path / "store"
    shutil.copytree(cfg.store_dir, store)
    with np.load(store / "train" / "models.npz") as m:
        n_models = len(m["index"])
    write_chunk(store, "train", 0, n_models,
                regional_models(corpus_cfg, sim_cfg, store, "train", 0, n_models), 0,
                folder="analytic_regional")
    pack_regional(store, "train")
    write_chunk(store, "train", 0, n_models,
                moment_models(corpus_cfg, sim_cfg, store, "train", 0, n_models, 2), 2,
                folder="analytic_moments")
    pack_stable(store, "train", "analytic_moments")
    return store


def test_covered_rows_are_the_stable_rows_with_every_feature(store):
    status = np.load(store / "train" / "analytic_status.npy")
    rows = covered_rows(store, "train")
    assert len(rows) > 0 and (status[rows] == STATUS_CODE["stable"]).all()
    fcd = np.load(store / "train" / "analytic_fcd.npy")
    assert np.isfinite(fcd[rows]).all()
    assert np.isfinite(np.load(store / "train" / f"{REGIONAL}.npy")[rows]).all()
    assert np.isfinite(np.load(store / "train" / f"{MOMENTS}.npy")[rows]).all()


def test_fc_moments_match_the_stored_targets(store):
    pairwise = np.load(store / "train" / "pairwise.npy")
    np.testing.assert_allclose(transform_fc_moments(fc_moments_of(pairwise)),
                               np.load(store / "train" / "fc_moments.npy"), atol=2e-4)
    twice = np.stack([fc_moments_of(pairwise)] * 2, axis=1)
    np.testing.assert_allclose(surrogate_fc_moments(twice),
                               np.load(store / "train" / "fc_moments.npy"), atol=2e-4)


def test_row_metrics_vanish_where_the_baseline_is_the_simulation(store):
    rows = covered_rows(store, "train")
    r = row_metrics(store, "train", rows, chunk=7)
    assert set(r) == ROW_METRICS_KEYS and all(len(v) == len(rows) for v in r.values())
    assert np.isfinite(summarise_rows(r)["total"])
    root = store / "train"
    for k, target in (("analytic_pairwise", "pairwise"), ("analytic_fcd", "fcd")):
        np.save(root / f"{k}.npy", np.load(root / f"{target}.npy"))
    # surrogate moments equal to the simulated ones: (R, 1, 3) raw moments of the target FC
    np.save(root / f"{MOMENTS}.npy", fc_moments_of(np.load(root / "pairwise.npy"))[:, None])
    exact = row_metrics(store, "train", rows)
    assert np.allclose(exact["pairwise"], 0) and np.allclose(exact["fcd"], 0)
    assert np.allclose(exact["fc_moments"], 0, atol=1e-6)
    assert np.allclose(exact["mean"], 0, atol=1e-6) and np.allclose(exact["ks"], 0, atol=1e-6)
    assert np.allclose(exact["corr"], 0, atol=1e-6)


def test_rows_with_an_autocorrelation_outside_its_bound_are_not_covered(store):
    rows = covered_rows(store, "train")
    root = store / "train"
    reg = np.load(root / f"{REGIONAL}.npy")
    reg[rows[0], 3, 5] = -7.5          # a lag-1 autocorrelation no process has
    np.save(root / f"{REGIONAL}.npy", reg)
    assert list(invalid_rows(store, "train", rows)) == [rows[0]]
    assert np.array_equal(covered_rows(store, "train"), rows[1:])
    assert np.array_equal(finite_rows(store, "train"), rows)
