"""The analytic-only baseline (architecture.md §7.18): the linearised network's statistics
(train/analytic.py) taken as the prediction and scored like a stage-1 model.

Per row with an analytic answer (`covered_rows`: status stable, FC, FCD, regional statistics
and surrogate FC moments finite), the prediction of each target group in the store's units:

    pairwise    analytic_pairwise (stable arctanh of the analytic FC)
    regional    pack.transform_regional(analytic_regional): mean and SD of the observed signal
                at the fixed point, skewness and excess kurtosis 0 (a Gaussian process), node
                strength of the analytic FC, correlation over one frame
    fc_moments  pack.transform_fc_moments of the mean, SD and skewness of the FC of each
                surrogate series (analytic_fc_moments), averaged over the surrogates: like the
                FCD, finite-sample statistics (the analytic FC is the population FC; an
                uncoupled network's FC spread is sampling noise, and the analytic FC of 5.5% of
                stable rows is exactly 0)
    fcd         analytic_fcd, the mean CDF of the surrogate series

z-scored with the store's normalisation, as a stage-1 model's prediction is. `row_metrics`
returns the arrays of train/evaluate.row_metrics, so evaluate.summarise_rows summarises them
and they compare row for row with a trained run's (scripts/row_metrics_dump.py). Rows without
an answer have no baseline prediction: under the working policy they are simulated. Where
the analytic FC is constant (exactly 0) its 1 - r is undefined (NaN; medians skip it).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from delssome_fm.train.analytic import MOMENTS, REGIONAL, STATUS_CODE
from delssome_fm.train.pack import transform_fc_moments, transform_regional
from delssome_fm.train.report import cost_terms

COUPLED_THRESHOLD = 0.05      # Stage1Config.coupled_threshold of every anchored run


LAG1_BOUND = 1.0 + 1e-6       # |autocorrelation| <= 1, up to rounding


def covered_rows(store_dir: Path, split: str, block: int = 50_000) -> np.ndarray:
    """Store rows of `split` with a valid analytic answer: `finite_rows` that are not
    `invalid_rows`."""
    finite = finite_rows(store_dir, split, block)
    return np.setdiff1d(finite, invalid_rows(store_dir, split, finite, block))


def finite_rows(store_dir: Path, split: str, block: int = 50_000) -> np.ndarray:
    """Store rows of `split` that are stable with finite analytic FC, FCD, regional statistics
    and surrogate FC moments."""
    root = Path(store_dir) / split
    status = np.load(root / "analytic_status.npy")
    arrays = [np.load(root / f"{k}.npy", mmap_mode="r")
              for k in ("analytic_pairwise", "analytic_fcd", REGIONAL, MOMENTS)]
    ok = status == STATUS_CODE["stable"]
    for a in arrays:
        if len(a) != len(status):
            raise ValueError(f"{root}: {len(a)} rows in an analytic array, {len(status)} statuses")
        for s in range(0, len(status), block):
            x = np.asarray(a[s:s + block])
            ok[s:s + block] &= np.isfinite(x.reshape(len(x), -1)).all(axis=1)
    return np.flatnonzero(ok)


def invalid_rows(store_dir: Path, split: str, rows: np.ndarray, block: int = 50_000,
                 ) -> np.ndarray:
    """The `rows` whose analytic regional statistics break a bound every stationary process
    keeps: a lag-1 autocorrelation outside [-1, 1]. sim/linear.py does not check the residual
    of the covariance equation; where the solve failed (relative residual ~3e2 in a test row
    at map radius 0.9993) or lost precision, this is where it shows (architecture.md §7.18)."""
    reg = np.load(Path(store_dir) / split / f"{REGIONAL}.npy", mmap_mode="r")
    bad = [r for s in range(0, len(rows), block) for r in rows[s:s + block][
        (np.abs(np.asarray(reg[rows[s:s + block]])[..., 5]) > LAG1_BOUND).any(axis=1)]]
    return np.asarray(bad, dtype=np.int64)


def fc_moments_of(pairwise: np.ndarray) -> np.ndarray:
    """(R, E) arctanh FC -> (R, 3) mean, SD and skewness of the FC (summary.fc_moments)."""
    v = np.tanh(np.asarray(pairwise, np.float64))
    c = v - v.mean(axis=1, keepdims=True)
    var = (c ** 2).mean(axis=1)
    return np.stack([v.mean(axis=1), np.sqrt(var), (c ** 3).mean(axis=1) / var ** 1.5], axis=1)


def surrogate_fc_moments(moments: np.ndarray) -> np.ndarray:
    """(R, S, 3) raw FC moments of S surrogate series -> (R, 3) the mean of their transformed
    values (pack.transform_fc_moments)."""
    return transform_fc_moments(moments).astype(np.float64).mean(axis=1)


def predictions(store_dir: Path, split: str, rows: np.ndarray) -> dict[str, np.ndarray]:
    """The baseline's prediction of each target group at `rows` (sorted, covered), in the
    store's units before z-scoring: pairwise (R, E), regional (R, N, 6), fc_moments (R, 3),
    fcd (R, L)."""
    root = Path(store_dir) / split
    load = lambda k: np.asarray(np.load(root / f"{k}.npy", mmap_mode="r")[rows])   # noqa: E731
    pairwise = load("analytic_pairwise")
    out = {"pairwise": pairwise, "regional": transform_regional(load(REGIONAL)),
           "fc_moments": surrogate_fc_moments(load(MOMENTS)),
           "fcd": load("analytic_fcd")}
    for k, v in out.items():
        if not np.isfinite(v).all():
            raise ValueError(f"{root}: non-finite baseline {k} at rows without an answer?")
    return out


def row_metrics(store_dir: Path, split: str, rows: np.ndarray, chunk: int = 20_000,
                ) -> dict[str, np.ndarray]:
    """The arrays of train/evaluate.row_metrics for the baseline at `rows` (covered rows of
    the split): MSE per group (z-scored with the store's normalisation; raw CDF for the FCD),
    pairwise sums for R^2, the cost terms between prediction and simulation, whether the
    simulated draw is coupled, and the model."""
    root = Path(store_dir) / split
    rows = np.sort(np.asarray(rows))
    with np.load(Path(store_dir) / "normalisation.npz") as n:
        norm = {k: n[k].astype(np.float64) for k in n.files}
    z = {g: (lambda x, g=g: (x - norm[f"{g}_mean"]) / norm[f"{g}_sd"])
         for g in ("pairwise", "regional", "fc_moments")}
    z["fcd"] = lambda x: x
    target = {g: np.load(root / f"{g}.npy", mmap_mode="r")
              for g in ("pairwise", "regional", "fc_moments", "fcd")}
    keys = ("regional", "pairwise", "fcd", "fc_moments", "sse_pairwise", "sum_pairwise",
            "sumsq_pairwise", "corr", "mean", "ks", "coupled")
    out = {k: [] for k in keys}
    for s in range(0, len(rows), chunk):
        r = rows[s:s + chunk]
        pred = predictions(store_dir, split, r)
        for g in ("regional", "pairwise", "fcd", "fc_moments"):
            p = z[g](pred[g].astype(np.float64))
            t = z[g](np.asarray(target[g][r], np.float64))
            d = (p - t) ** 2
            out[g].append(d.reshape(len(d), -1).mean(axis=1))
            if g == "pairwise":
                out["sse_pairwise"].append(d.sum(axis=1))
                out["sum_pairwise"].append(t.sum(axis=1))
                out["sumsq_pairwise"].append((t ** 2).sum(axis=1))
        fc_true = np.tanh(np.asarray(target["pairwise"][r], np.float64))
        terms = cost_terms(np.tanh(pred["pairwise"].astype(np.float64)), fc_true,
                           pred["fcd"].astype(np.float64), np.asarray(target["fcd"][r], np.float64))
        for k, v in terms.items():
            out[k].append(v)
        out["coupled"].append(fc_true.mean(axis=1) > COUPLED_THRESHOLD)
    res = {k: np.concatenate(v) for k, v in out.items()}
    res["model"] = np.load(root / "model.npy", mmap_mode="r")[rows]
    return res
