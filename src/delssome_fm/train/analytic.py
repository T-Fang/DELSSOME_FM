"""Analytic features of a training store's rows (architecture.md §7.14): for each draw, the FC
and FCD of its linearised network (sim/linear.py), to be read by the network as inputs.

Per row of a store split:

    analytic_status    int8   STATUS_CODE: 0 stable, 1 unstable, 2 none (sim/linear.STATUSES),
                              3 a region without variance in the linearised network
    analytic_decay     f32    the slowest mode's decay rate, 1/s (NaN for status 2)
    analytic_pairwise  f32 E  arctanh of the analytic FC upper triangle, as the target
                              `pairwise` before z-scoring (summary.stable_arctanh); NaN unless 0
    analytic_fcd       f32 L  the FCD CDF at the store's L levels, the mean over n_surrogates
                              surrogate series (summary.summarize on each); NaN unless status 0

A row's parameters are the store's float32 theta and psi (what the simulator ran), its SC the
model's group SC rescaled as the simulator sees it, and its start the model's fixed point
(sampler ModelSample.rest; zero without one). A surrogate's random numbers depend only on
(corpus seed, split, model index, draw, surrogate number), so any chunking gives the same rows.

`analytic_models` computes the rows of a range of store models; a job writes them with
`write_chunk`; `pack_analytic` checks that the chunks cover the split exactly once and writes
the four arrays into the store split. `analytic_single_model` does a split that holds one
model given by its card (the reference-model stores, sim/reference_eval.py) in one go.

Patching (architecture.md §7.17). When sim/linear.py changes in a way that can only change
rows without a stable answer (the finite-difference Jacobian, the "integrator" status), those
rows are recomputed (`analytic_models(only=...)`, chunks under <store>/analytic_patch/<split>/)
and written over the packed arrays by `patch_analytic`, which keeps the old status and decay
as analytic_{status,decay}_v1.npy. Rows with a stable answer are unchanged by such a change:
their search never met a non-finite Jacobian, and their map contracts.

Regional statistics (architecture.md §7.18, for the analytic-only baseline). For the rows
whose packed status is stable, `regional_models` recomputes the linearisation and writes

    analytic_regional  f64 (N, 6)  summary.regional_statistics' columns of the linearised
                                   network (sim/linear.regional_statistics), raw (pack.py
                                   transforms them as the target); NaN unless stable.
                                   float64: in a few rows (0.005%) the linearised SD exceeds
                                   float32's range (architecture.md §7.18)

and `moment_models` (chunks under <store>/analytic_moments/<split>/)

    analytic_fc_moments  f64 (S, 3)  mean, SD and skewness of the FC of each of the S surrogate
                                     series that gave analytic_fcd (the same random numbers):
                                     the FC moments are finite-sample statistics (an uncoupled
                                     network's FC spread is sampling noise), which the analytic
                                     FC alone does not give

in chunks under <store>/analytic_regional/<split>/; `pack_stable` writes either array and
<array>_summary.json (how many stable rows were recomputed as stable; a row whose
recomputed variance is no longer positive, a borderline "no_variance" row, gets NaN).
"""

from __future__ import annotations

import functools
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from delssome_fm.config import CorpusConfig, SimConfig
from delssome_fm.sim.corpus import SPLIT_STREAM, model_sample
from delssome_fm.sim.integrate import rescale_sc
from delssome_fm.sim.linear import LinearModel, analytic_fc, regional_statistics, surrogate
from delssome_fm.sim.summary import (fc_moments, fcd_levels, functional_connectivity,
                                     stable_arctanh, summarize)
from delssome_fm.spec.card import ModelCard
from delssome_fm.spec.compile import compile_card

ANALYTIC_TAG = 8          # random stream [seed, split, index, 8, draw, surrogate] (corpus.py: 1-7)
STATUS_CODE = {"stable": 0, "unstable": 1, "none": 2, "no_variance": 3, "integrator": 4}
ARRAYS = ("analytic_status", "analytic_decay", "analytic_pairwise", "analytic_fcd")
REGIONAL = "analytic_regional"
MOMENTS = "analytic_fc_moments"
STABLE_PASSES = {"analytic_regional": REGIONAL, "analytic_moments": MOMENTS}  # folder -> array
FOLDERS = ("analytic", "analytic_patch", *STABLE_PASSES)            # chunk folders of a store


def analytic_models(corpus_cfg: CorpusConfig, sim_cfg: SimConfig, store_dir: Path, split: str,
                    first: int, stop: int, n_surrogates: int,
                    only: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """The analytic features of store models first..stop-1 of `split`, one row per store row
    of theirs, in store order; also `row` (R,), the rows' store indices. only: a boolean
    mask over the split's rows; then just those rows (a model without one is skipped)."""
    rows, n_regions, n_levels, draws = _store_draws(corpus_cfg, store_dir, split, first, stop,
                                                    only)
    out = _empty(rows, n_regions, n_levels)
    for k, linear, x0, theta, psi, sc, seed in draws:
        _row(out, k, linear, x0, theta, psi, sc, sim_cfg, seed, n_surrogates)
    return out


def regional_models(corpus_cfg: CorpusConfig, sim_cfg: SimConfig, store_dir: Path, split: str,
                    first: int, stop: int) -> dict[str, np.ndarray]:
    """REGIONAL_ARRAYS of the rows of store models first..stop-1 whose packed analytic_status
    is stable (module docstring), with `row`: the linearisation recomputed, its status
    (`regional_status`, STATUS_CODE) and, if stable, its regional statistics."""
    status = np.load(Path(store_dir) / split / "analytic_status.npy")
    rows, n_regions, _, draws = _store_draws(corpus_cfg, store_dir, split, first, stop,
                                             status == STATUS_CODE["stable"])
    out = {"row": rows, "regional_status": np.full(len(rows), -1, np.int8),
           REGIONAL: np.full((len(rows), n_regions, 6), np.nan, np.float64)}
    for k, linear, x0, theta, psi, sc, _ in draws:
        lin = linear.linearise(x0, theta, psi, sc, sim_cfg.dt)
        status = _status(lin)
        out["regional_status"][k] = STATUS_CODE[status]
        if status == "stable":
            out[REGIONAL][k] = regional_statistics(lin, linear.observed_mean(lin), sim_cfg)
    return out


def moment_models(corpus_cfg: CorpusConfig, sim_cfg: SimConfig, store_dir: Path, split: str,
                  first: int, stop: int, n_surrogates: int) -> dict[str, np.ndarray]:
    """MOMENTS (module docstring) of the rows of store models first..stop-1 whose packed
    analytic_status is stable, with `row` and the recomputed status (`regional_status`)."""
    status = np.load(Path(store_dir) / split / "analytic_status.npy")
    rows, _, _, draws = _store_draws(corpus_cfg, store_dir, split, first, stop,
                                     status == STATUS_CODE["stable"])
    out = {"row": rows, "regional_status": np.full(len(rows), -1, np.int8),
           MOMENTS: np.full((len(rows), n_surrogates, 3), np.nan, np.float64)}
    moments = _moments()
    for k, linear, x0, theta, psi, sc, seed in draws:
        lin = linear.linearise(x0, theta, psi, sc, sim_cfg.dt)
        s = _status(lin)
        out["regional_status"][k] = STATUS_CODE[s]
        if s == "stable":
            for j in range(n_surrogates):
                y = surrogate(lin, sim_cfg, np.random.default_rng([*seed, j]))
                out[MOMENTS][k, j] = np.asarray(moments(jnp.asarray(y, jnp.float32)), np.float64)
    return out


@functools.lru_cache(maxsize=None)
def _moments():
    """(T, N) series -> (3,) its FC moments, as the corpus computes them (float32 series)."""
    return jax.jit(lambda y: fc_moments(functional_connectivity(y)))


def _status(lin) -> str:
    """The row's status: the linearisation's, or "no_variance" when it is stable but a
    region's observed signal has no finite positive variance."""
    if lin.status != "stable":
        return lin.status
    var = np.diag(lin.read @ lin.cov @ lin.read.T)
    return "stable" if (np.isfinite(var).all() and (var > 0).all()) else "no_variance"


def _store_draws(corpus_cfg: CorpusConfig, store_dir: Path, split: str, first: int, stop: int,
                 only: np.ndarray | None):
    """(rows, N, L, draws) for store models first..stop-1 of `split` (only: a boolean mask over
    the split's rows): the rows' store indices, the number of regions and FCD levels, and an
    iterator over the rows giving (position in rows, LinearModel, x0, theta, psi, rescaled SC,
    random seed of the row)."""
    root = Path(store_dir) / split
    with np.load(root / "models.npz") as m:
        index, group, n_rows, offsets = m["index"], m["sc_group"], m["n_rows"], m["node_offset"]
    if not 0 <= first < stop <= len(index):
        raise ValueError(f"models {first}..{stop - 1} outside the split's 0..{len(index) - 1}")
    start = np.concatenate([[0], np.cumsum(n_rows)])
    theta, psi, draw = (np.load(root / f"{k}.npy", mmap_mode="r")
                        for k in ("theta", "psi", "draw"))
    n_levels = np.load(root / "fcd.npy", mmap_mode="r").shape[1]
    sc = np.load(root / "sc.npy")                    # (G, N, N), each divided by its maximum
    rows = np.arange(start[first], start[stop])
    if only is not None:
        if len(only) != start[-1]:
            raise ValueError(f"only has {len(only)} entries, the split {start[-1]} rows")
        rows = rows[np.asarray(only[start[first]:start[stop]], bool)]
    position = {int(r): k for k, r in enumerate(rows)}

    def draws():
        for m in range(first, stop):
            if not any(int(r) in position for r in range(start[m], start[m + 1])):
                continue
            sample = model_sample(corpus_cfg, split, int(index[m]))
            card = sample.card
            compiled = compile_card(card)
            if compiled.dag.n_nodes != offsets[m + 1] - offsets[m]:
                raise ValueError(f"{split} model {m} (candidate {index[m]}): the sampled card "
                                 f"has {compiled.dag.n_nodes} DAG nodes, the store "
                                 f"{offsets[m + 1] - offsets[m]}: not the store's corpus")
            linear = LinearModel(compiled)
            P, K, V = len(card.regional_params), len(card.global_params), card.n_states
            x0 = np.tile(sample.rest if sample.rest is not None else np.zeros(V),
                         (sc.shape[1], 1))
            sc_m = np.asarray(rescale_sc(jnp.asarray(sc[group[m]])))
            for r in range(start[m], start[m + 1]):
                if r in position:
                    seed = [corpus_cfg.seed, SPLIT_STREAM[split], int(index[m]), ANALYTIC_TAG,
                            int(draw[r])]
                    yield position[r], linear, x0, theta[r, :, :P], psi[r, :K], sc_m, seed

    return rows, sc.shape[1], n_levels, draws()


def _empty(rows: np.ndarray, n_regions: int, n_levels: int) -> dict[str, np.ndarray]:
    E = n_regions * (n_regions - 1) // 2
    return {"row": rows, "analytic_status": np.full(len(rows), -1, np.int8),
            "analytic_decay": np.full(len(rows), np.nan, np.float32),
            "analytic_pairwise": np.full((len(rows), E), np.nan, np.float32),
            "analytic_fcd": np.full((len(rows), n_levels), np.nan, np.float32)}


def analytic_single_model(root: Path, card: ModelCard, sim_cfg: SimConfig, seed: list[int],
                          n_surrogates: int) -> dict[str, float]:
    """Write the ARRAYS of a store split `root` whose rows are all draws of `card` (one model,
    one SC), started at zero; returns the share of each status. A surrogate's random numbers
    are [*seed, ANALYTIC_TAG, the row's draw, surrogate number]."""
    with np.load(root / "models.npz") as m:
        if len(m["index"]) != 1:
            raise ValueError(f"{root} holds {len(m['index'])} models, expected one")
    theta, psi, draw = (np.load(root / f"{k}.npy", mmap_mode="r")
                        for k in ("theta", "psi", "draw"))
    n_levels = np.load(root / "fcd.npy", mmap_mode="r").shape[1]
    sc = np.asarray(rescale_sc(jnp.asarray(np.load(root / "sc.npy")[0])))
    linear = LinearModel(compile_card(card))
    P, K, V = len(card.regional_params), len(card.global_params), card.n_states
    out = _empty(np.arange(len(theta)), len(sc), n_levels)
    for r in range(len(theta)):
        _row(out, r, linear, np.zeros((len(sc), V)), theta[r, :, :P], psi[r, :K], sc, sim_cfg,
             [*seed, ANALYTIC_TAG, int(draw[r])], n_surrogates)
    for k in ARRAYS:
        np.save(root / f"{k}.npy", out[k])
    status = out["analytic_status"]
    shares = {name: float((status == code).mean()) for name, code in STATUS_CODE.items()}
    (root / "analytic_summary.json").write_text(json.dumps(
        {"rows": int(len(status)), "n_surrogates": n_surrogates, "statuses": list(STATUS_CODE),
         **shares}, indent=2))
    return shares


def _row(out: dict, k: int, linear: LinearModel, x0, theta, psi, sc, sim_cfg: SimConfig,
         seed: list[int], n_surrogates: int) -> None:
    lin = linear.linearise(x0, theta, psi, sc, sim_cfg.dt)
    status = _status(lin)
    out["analytic_status"][k] = STATUS_CODE[status]
    out["analytic_decay"][k] = lin.decay
    if status != "stable":
        return
    out["analytic_pairwise"][k] = np.asarray(
        stable_arctanh(jnp.asarray(analytic_fc(lin), jnp.float32)))
    fcd = _fcd(sim_cfg, sim_cfg.fcd_bins // out["analytic_fcd"].shape[1])
    cdfs = []
    for j in range(n_surrogates):
        y = surrogate(lin, sim_cfg, np.random.default_rng([*seed, j]))
        counts = np.asarray(fcd(jnp.asarray(y, jnp.float32)), np.float64)
        cdfs.append(counts / counts[-1])
    out["analytic_fcd"][k] = np.mean(cdfs, axis=0)   # NaN if a surrogate's FCD is undefined


@functools.lru_cache(maxsize=None)
def _fcd(sim_cfg: SimConfig, stride: int):
    """(T, N) series -> the FCD CDF's counts at the stored levels, compiled once per process:
    a job's memory then grows only by each model's own jitted functions (about 15 MB a model;
    clearing JAX's caches per model instead recompiled this and grew by 100 MB a model)."""
    return jax.jit(lambda y: fcd_levels(summarize(y, sim_cfg).fcd_cdf, stride))


def chunk_path(store_dir: Path, split: str, first: int, stop: int,
               folder: str = "analytic") -> Path:
    if folder not in FOLDERS:
        raise ValueError(f"chunk folder {folder!r}, expected one of {FOLDERS}")
    return Path(store_dir) / folder / split / f"models{first:06d}-{stop:06d}.npz"


def write_chunk(store_dir: Path, split: str, first: int, stop: int, arrays: dict[str, np.ndarray],
                n_surrogates: int, folder: str = "analytic") -> Path:
    path = chunk_path(store_dir, split, first, stop, folder)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")               # write then rename: never a partial chunk
    np.savez(tmp, first=first, stop=stop, n_surrogates=n_surrogates, **arrays)
    tmp.replace(path)
    return path


def pack_analytic(store_dir: Path, split: str) -> dict[str, int | float]:
    """Write the split's ARRAYS (<store_dir>/<split>/<name>.npy) from its chunks and return a
    summary. Raises unless the chunks cover every model once, hold every store row in order,
    and were made with one number of surrogates."""
    root = Path(store_dir) / split
    with np.load(root / "models.npz") as m:
        n = int(m["n_rows"].sum())
    chunks = _covering_chunks(store_dir, split, "analytic")
    with np.load(chunks[0]) as d:
        shapes = {k: (n, *d[k].shape[1:]) for k in ARRAYS}
        dtypes = {k: d[k].dtype for k in ARRAYS}
        surrogates = int(d["n_surrogates"])
    out = {k: np.lib.format.open_memmap(root / f"{k}.tmp.npy", mode="w+", dtype=dtypes[k],
                                        shape=shapes[k]) for k in ARRAYS}
    at = 0
    for c in chunks:
        with np.load(c) as d:
            if int(d["n_surrogates"]) != surrogates:
                raise ValueError(f"{c}: {int(d['n_surrogates'])} surrogates, {chunks[0]} has "
                                 f"{surrogates}")
            rows = d["row"]
            if not np.array_equal(rows, np.arange(at, at + len(rows))):
                raise ValueError(f"{c}: rows {rows[:2]}..{rows[-2:]}, expected {at}.."
                                 f"{at + len(rows) - 1}")
            for k in ARRAYS:
                out[k][at:at + len(rows)] = d[k]
            at += len(rows)
    if at != n:
        raise ValueError(f"{split}: the chunks hold {at} rows, the store {n}")
    status = np.asarray(out["analytic_status"])
    if (status < 0).any():
        raise ValueError(f"{split}: {int((status < 0).sum())} rows were never computed")
    for k in ARRAYS:
        out[k].flush()
        (root / f"{k}.tmp.npy").replace(root / f"{k}.npy")
    summary = {"rows": n, "n_surrogates": surrogates, "statuses": list(STATUS_CODE),
               **{name: float((status == code).mean()) for name, code in STATUS_CODE.items()}}
    (root / "analytic_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def _covering_chunks(store_dir: Path, split: str, folder: str) -> list[Path]:
    """The chunks of `folder` for `split`, in order; raises unless they cover the split's
    models once each, without gaps."""
    with np.load(Path(store_dir) / split / "models.npz") as m:
        n_models = len(m["index"])
    chunks = sorted((Path(store_dir) / folder / split).glob("models*.npz"))
    chunks = [c for c in chunks if not c.name.endswith(".tmp.npz")]
    spans = [tuple(int(x) for x in c.stem[len("models"):].split("-")) for c in chunks]
    joined = spans and [a for a, _ in spans] == [0] + [b for _, b in spans[:-1]]
    if not joined or spans[-1][1] != n_models:
        raise ValueError(f"{split}: the {folder} chunks cover models {spans[:3]}...{spans[-3:]}, "
                         f"expected 0..{n_models} without gaps or overlaps")
    return chunks


def pack_stable(store_dir: Path, split: str, folder: str) -> dict[str, int | float]:
    """Write the array of a pass over the stable rows (STABLE_PASSES[folder]) into
    <store_dir>/<split>/<array>.npy from its chunks (NaN in rows that are not stable), and
    <array>_summary.json; returns the summary. Raises unless the chunks cover every model once
    and hold exactly the split's stable rows."""
    name = STABLE_PASSES[folder]
    root = Path(store_dir) / split
    status = np.load(root / "analytic_status.npy")
    targets = np.flatnonzero(status == STATUS_CODE["stable"])
    chunks = _covering_chunks(store_dir, split, folder)
    with np.load(chunks[0]) as d:
        shape = d[name].shape[1:]
    out = np.lib.format.open_memmap(root / f"{name}.tmp.npy", mode="w+", dtype=np.float64,
                                    shape=(len(status), *shape))
    out[:] = np.nan
    rows, recomputed = [], []
    for c in chunks:
        with np.load(c) as d:
            if d[name].dtype != np.float64:   # float32 under/overflows extreme statistics
                raise ValueError(f"{c}: {name} is {d[name].dtype}, expected float64 "
                                 "(written before commit b6684f8? recompute the chunk)")
            out[d["row"]] = d[name]
            rows.append(d["row"])
            recomputed.append(d["regional_status"])
    rows, recomputed = np.concatenate(rows), np.concatenate(recomputed)
    if not np.array_equal(rows, targets):
        raise ValueError(f"{split}: the {folder} chunks hold {len(rows)} rows, the split has "
                         f"{len(targets)} stable rows (or they differ)")
    if (recomputed < 0).any():
        raise ValueError(f"{split}: {int((recomputed < 0).sum())} rows were never computed")
    finite = np.isfinite(np.asarray(out[targets])).reshape(len(targets), -1).all(axis=1)
    stable = recomputed == STATUS_CODE["stable"]
    unexplained = finite != stable
    if name == MOMENTS:
        # the surrogate series that gave analytic_fcd: where they failed for the FCD (float32
        # overflow of a huge variance, an undefined window), the moments may fail as well
        fcd_ok = np.isfinite(np.load(root / "analytic_fcd.npy", mmap_mode="r")[targets]).all(axis=1)
        unexplained &= ~(stable & ~fcd_ok)
    if unexplained.any():
        raise ValueError(f"{split}: {name} is finite in {int(finite.sum())} rows, "
                         f"{int(stable.sum())} were recomputed as stable "
                         f"({int(unexplained.sum())} rows unexplained)")
    out.flush()
    (root / f"{name}.tmp.npy").replace(root / f"{name}.npy")
    summary = {"rows": int(len(status)), "stable_rows": int(len(targets)),
               "recomputed": {s: int((recomputed == code).sum())
                              for s, code in STATUS_CODE.items()},
               "finite_rows": int(finite.sum()),
               "stable_not_finite": int((stable & ~finite).sum())}
    (root / f"{name}_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def pack_regional(store_dir: Path, split: str) -> dict[str, int | float]:
    return pack_stable(store_dir, split, "analytic_regional")


def patch_targets(store_dir: Path, split: str) -> np.ndarray:
    """(R,) bool: the rows a patch recomputes, those without a stable answer in the packed
    arrays. Raises if the split was patched already (the targets would be the new ones)."""
    root = Path(store_dir) / split
    if (root / "analytic_status_v1.npy").is_file():
        raise ValueError(f"{root} was patched already (analytic_status_v1.npy exists)")
    return np.load(root / "analytic_status.npy") != STATUS_CODE["stable"]


def patch_analytic(store_dir: Path, split: str) -> dict[str, int | float]:
    """Write the patch chunks (<store>/analytic_patch/<split>/) over the packed ARRAYS of the
    split, keeping the old status and decay as analytic_{status,decay}_v1.npy; returns the
    new summary. Raises unless the chunks hold exactly the patch targets, once each, and the
    targets' old FC and FCD are all NaN (so nothing with a value is overwritten)."""
    root = Path(store_dir) / split
    targets = np.flatnonzero(patch_targets(store_dir, split))
    chunks = sorted(c for c in (Path(store_dir) / "analytic_patch" / split).glob("models*.npz")
                    if not c.name.endswith(".tmp.npz"))
    if not chunks:
        raise FileNotFoundError(f"no patch chunks for {split}")
    rows = np.concatenate([np.load(c)["row"] for c in chunks])
    if not np.array_equal(np.sort(rows), targets) or len(np.unique(rows)) != len(rows):
        raise ValueError(f"{split}: the patch chunks hold {len(rows)} rows ({len(np.unique(rows))} "
                         f"distinct), the targets are {len(targets)} rows")
    arrays = {k: np.load(root / f"{k}.npy", mmap_mode="r+") for k in ARRAYS}
    for k in ("analytic_pairwise", "analytic_fcd"):
        if not np.isnan(arrays[k][targets]).all():
            raise ValueError(f"{split}: some target rows have values in {k}: not a patch of rows "
                             f"without an answer")
    for k in ("analytic_status", "analytic_decay"):
        np.save(root / f"{k}_v1.tmp.npy", np.asarray(arrays[k]))
        (root / f"{k}_v1.tmp.npy").replace(root / f"{k}_v1.npy")
    surrogates = set()
    for c in chunks:
        with np.load(c) as d:
            surrogates.add(int(d["n_surrogates"]))
            for k in ARRAYS:
                arrays[k][d["row"]] = d[k]
    for a in arrays.values():
        a.flush()
    status = np.asarray(arrays["analytic_status"])
    summary = {"rows": int(len(status)), "n_surrogates": sorted(surrogates),
               "patched_rows": int(len(targets)), "statuses": list(STATUS_CODE),
               **{name: float((status == code).mean()) for name, code in STATUS_CODE.items()}}
    (root / "analytic_summary.json").write_text(json.dumps(summary, indent=2))
    return summary
