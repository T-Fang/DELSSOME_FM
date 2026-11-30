"""The analytic-only baseline's report (train/analytic_baseline.py, architecture.md §7.18):
the linearised network's statistics scored as a stage-1 model's predictions are.

    data   needs analytic_regional.npy in val and test (scripts/pack_analytic.py --regional).
           Writes, under --out (default outputs/report_sinh/analytic_only):
             row_metrics_<split>.npz   per covered row, as scripts/row_metrics_dump.py's
             report_data.npz           cost terms vs simulation on the covered test rows, the
                                       training-average reference and four examples (as
                                       scripts/model_report_data.py; plot_stage1_report.py)
             comparison.npz            the reference models' fitted sets (as model_report_data.py)
             reference_variants.npz    regime call and cost terms per row of the synthetic test
                                       sample and each reference split (as
                                       scripts/reference_variants_compare.py; rows without an
                                       answer: NaN), with a summary over the covered rows
    table  needs `data` and the runs' row_metrics_<split>.npz: writes
           <table-out>/analytic_baseline_table.md and .csv, the baseline and the anchored runs
           on the same covered rows.

    python scripts/analytic_baseline_report.py data
    python scripts/analytic_baseline_report.py table
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from delssome_fm.config import ReferenceEvalConfig, TrainingDataConfig, load_config
from delssome_fm.train.analytic import STATUS_CODE
from delssome_fm.train.analytic_baseline import (COUPLED_THRESHOLD, finite_rows, invalid_rows,
                                                 row_metrics)
from delssome_fm.train.data import Composition, TrainingStore, subset_rows
from delssome_fm.train.evaluate import summarise_rows
from delssome_fm.train.report import cost_terms

RUNS = {   # anchored runs (comparison_table.py ANCHORED) and their short labels
    "anch_ptok_raw_cost": "no analytic input",
    "anch_ptok_raw_cost_s300k": "no analytic input, 300k steps",
    "anch_anfc_heads": "analytic FC → heads",
    "anch_anfc_tokens": "analytic FC → tokens",
    "anch_anfc_both": "analytic FC → both",
    "anch_anfcd_heads": "analytic FC+FCD → heads",
    "anch_anfcd_tokens": "analytic FC+FCD → tokens",
    "anch_anfcd_both": "analytic FC+FCD → both",
}
REFERENCE_ROWS = 20_000       # training rows averaged for the reference (model_report_data.py)
VARIANT_TEST_ROWS = 20_000    # synthetic test rows (reference_variants_compare.py)
TERMS = ("corr", "mean", "ks")


def raw_fc(pairwise) -> np.ndarray:
    return np.tanh(np.asarray(pairwise, np.float64))


def training_average(store_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    """Mean simulated FC and FCD CDF over REFERENCE_ROWS of the rows the anchored runs trained
    on (100k models, every draw; seed 0), as train/report.training_average."""
    store = TrainingStore(store_dir, "train")
    rows = subset_rows(store, Composition(100_000, 100, None, COUPLED_THRESHOLD, False))
    rows = np.sort(np.random.default_rng(0).choice(rows, min(REFERENCE_ROWS, len(rows)),
                                                   replace=False))
    root = Path(store_dir) / "train"
    fc = raw_fc(np.load(root / "pairwise.npy", mmap_mode="r")[rows]).mean(axis=0)
    cdf = np.asarray(np.load(root / "fcd.npy", mmap_mode="r")[rows], np.float64).mean(axis=0)
    return fc, cdf


def report_data(store_dir: Path, rows: np.ndarray, r: dict, fc_avg, cdf_avg,
                chunk: int = 20_000) -> dict:
    """As train/report.prediction_vs_simulation, on the covered test rows `rows` with the
    baseline's row metrics `r`."""
    root = Path(store_dir) / "test"
    pairwise = np.load(root / "pairwise.npy", mmap_mode="r")
    fcd = np.load(root / "fcd.npy", mmap_mode="r")
    ref, true_mean = {k: [] for k in TERMS}, []
    for s in range(0, len(rows), chunk):
        idx = rows[s:s + chunk]
        fc_true = raw_fc(pairwise[idx])
        cdf_true = np.asarray(fcd[idx], np.float64)
        t = cost_terms(np.broadcast_to(fc_avg, fc_true.shape), fc_true,
                       np.broadcast_to(cdf_avg, cdf_true.shape), cdf_true)
        for k in TERMS:
            ref[k].append(t[k])
        true_mean.append(fc_true.mean(axis=1))
    true_mean_fc = np.concatenate(true_mean)
    coupled = true_mean_fc > COUPLED_THRESHOLD
    defined = np.isfinite(r["corr"])      # not where the analytic FC is constant (exactly 0)
    realistic = coupled & (true_mean_fc < 0.9) & defined
    order = np.flatnonzero(realistic)[np.argsort(r["corr"][realistic])]
    uncoupled = np.flatnonzero(~coupled & defined)[np.argsort(r["corr"][~coupled & defined])]
    picks = [order[int(q * (len(order) - 1))] for q in (0.1, 0.5, 0.9)]
    picks.append(uncoupled[len(uncoupled) // 2])
    ex = rows[picks]
    out = {f"model_{k}": r[k] for k in TERMS}
    out.update({f"reference_{k}": np.concatenate(v) for k, v in ref.items()})
    out.update(true_mean_fc=true_mean_fc, example_rows=ex,
               example_fc_pred=raw_fc(np.load(root / "analytic_pairwise.npy", mmap_mode="r")[ex]),
               example_fc_true=raw_fc(pairwise[ex]),
               example_cdf_pred=np.asarray(np.load(root / "analytic_fcd.npy", mmap_mode="r")[ex]),
               example_cdf_true=np.asarray(fcd[ex]))
    return out


def reference_comparison(store_dir: Path, name: str, fc_avg, cdf_avg) -> dict:
    """As train/report.reference_comparison, with the analytic FC and FCD of repeat 0 as the
    prediction."""
    roots = [Path(store_dir) / f"{name}_r{k}" for k in (0, 1)]
    draws = [np.load(root / "draw.npy") for root in roots]
    common = np.intersect1d(*draws)
    rows = [np.searchsorted(d, common) for d in draws]
    status = np.load(roots[0] / "analytic_status.npy")[rows[0]]
    if (status != STATUS_CODE["stable"]).any():
        raise ValueError(f"{name}: {int((status != 0).sum())} fitted sets without an analytic "
                         f"answer; the reference figures expect every set")
    fc = [raw_fc(np.load(root / "pairwise.npy")[rw]) for root, rw in zip(roots, rows)]
    cdf = [np.load(root / "fcd.npy")[rw].astype(np.float64) for root, rw in zip(roots, rows)]
    fc_pred = raw_fc(np.load(roots[0] / "analytic_pairwise.npy")[rows[0]])
    cdf_pred = np.load(roots[0] / "analytic_fcd.npy")[rows[0]].astype(np.float64)
    model = cost_terms(fc_pred, fc[0], cdf_pred, cdf[0])
    floor = cost_terms(fc[1], fc[0], cdf[1], cdf[0])
    ref = cost_terms(np.broadcast_to(fc_avg, fc[0].shape), fc[0],
                     np.broadcast_to(cdf_avg, cdf[0].shape), cdf[0])
    pick = int(np.argsort(fc[0].mean(1))[len(common) // 2])
    out = {f"model_{k}": v for k, v in model.items()}
    out.update({f"floor_{k}": v for k, v in floor.items()})
    out.update({f"reference_{k}": v for k, v in ref.items()})
    out.update(sets=common, example_set=common[pick], true_mean_fc=fc[0].mean(1),
               example_fc_pred=fc_pred[pick], example_fc_true=fc[0][pick],
               example_cdf_pred=cdf_pred[pick], example_cdf_true=cdf[0][pick])
    return out


def regime_rows(root: Path, rows: np.ndarray, invalid: np.ndarray = ()) -> dict[str, np.ndarray]:
    """As train/report.regime_rows for the baseline; rows without a valid analytic answer
    (status not stable, non-finite FC, or among `invalid`) get NaN prediction and terms, and
    `answered` False."""
    status = np.load(root / "analytic_status.npy")[rows]
    pred = np.load(root / "analytic_pairwise.npy", mmap_mode="r")[rows]
    answered = ((status == STATUS_CODE["stable"]) & np.isfinite(pred).all(axis=1)
                & ~np.isin(rows, invalid))
    fc_true = raw_fc(np.load(root / "pairwise.npy", mmap_mode="r")[rows])
    out = {"true_mean_fc": fc_true.mean(1), "pred_mean_fc": np.full(len(rows), np.nan),
           "answered": answered, **{k: np.full(len(rows), np.nan) for k in TERMS}}
    if answered.any():
        fc_pred = raw_fc(pred[answered])
        cdf_pred = np.asarray(np.load(root / "analytic_fcd.npy", mmap_mode="r")[rows][answered],
                              np.float64)
        cdf_true = np.asarray(np.load(root / "fcd.npy", mmap_mode="r")[rows][answered], np.float64)
        out["pred_mean_fc"][answered] = fc_pred.mean(1)
        t = cost_terms(fc_pred, fc_true[answered], cdf_pred, cdf_true)
        for k in TERMS:
            out[k][answered] = t[k]
    return out


def regime_summary(r: dict, mask: np.ndarray | None = None) -> dict[str, float]:
    """Rows, coupled share, recall of each simulated regime by the regime call and median cost
    terms, over the rows in `mask` (default: every row with an answer)."""
    mask = r["answered"] if mask is None else mask
    coupled = r["true_mean_fc"][mask] > COUPLED_THRESHOLD
    called = r["pred_mean_fc"][mask] > COUPLED_THRESHOLD
    out = {"rows": int(mask.sum()), "coupled_share": float(coupled.mean())}
    for regime, m in (("coupled", coupled), ("uncoupled", ~coupled)):
        out[f"rows_{regime}"] = int(m.sum())
        out[f"recall_{regime}"] = (float((called[m] == (regime == "coupled")).mean())
                                   if m.any() else float("nan"))
        for t in TERMS:
            out[f"{t}_{regime}"] = float(np.nanmedian(r[t][mask][m])) if m.any() else float("nan")
    return out


def data(args) -> None:
    store = load_config(args.config, TrainingDataConfig).store_dir
    ref_cfg = load_config(args.reference_config, ReferenceEvalConfig)
    args.out.mkdir(parents=True, exist_ok=True)
    fc_avg, cdf_avg = training_average(store)
    coverage, invalid = {}, {}
    for split in ("val", "test"):
        finite = finite_rows(store, split)
        invalid[split] = invalid_rows(store, split, finite)
        rows = np.setdiff1d(finite, invalid[split])
        r = row_metrics(store, split, rows)
        np.savez(args.out / f"row_metrics_{split}.npz", checkpoint="analytic only", rows=rows, **r)
        status = np.load(store / split / "analytic_status.npy")
        coverage[split] = {"rows": int(len(status)), "covered": int(len(rows)),
                           "invalid": int(len(invalid[split])),
                           "invalid_rows": invalid[split].tolist(),
                           **{name: int((status == code).sum())
                              for name, code in STATUS_CODE.items()}}
        print(split, json.dumps(coverage[split]),
              json.dumps({k: round(v, 4) for k, v in summarise_rows(r).items()}), flush=True)
        if split == "test":
            d = report_data(store, rows, r, fc_avg, cdf_avg)
            np.savez(args.out / "report_data.npz", **{f"best_{k}": v for k, v in d.items()})
    (args.out / "coverage.json").write_text(json.dumps(coverage, indent=2))
    arrays = {}
    for name in ref_cfg.models:
        c = reference_comparison(ref_cfg.output_dir / "store", name, fc_avg, cdf_avg)
        arrays.update({f"{name}_{k}": v for k, v in c.items()})
    np.savez(args.out / "comparison.npz", checkpoint="analytic only", **arrays)
    # regime call: the synthetic test sample of reference_variants_compare.py and each variant
    n_test = len(np.load(store / "test" / "model.npy", mmap_mode="r"))
    splits = {"synthetic_test": (store / "test", np.sort(np.random.default_rng(0).choice(
        np.arange(n_test), VARIANT_TEST_ROWS, replace=False)), invalid["test"])}
    for name in ref_cfg.models:
        for v in ("r0", "scrambled", "random"):
            root = ref_cfg.output_dir / "store" / f"{name}_{v}"
            splits[f"{name}_{v}"] = (root, np.arange(len(np.load(root / "model.npy", mmap_mode="r"))),
                                     np.array([], np.int64))
    arrays, table = {}, {}
    for split, (root, rows, bad) in splits.items():
        r = regime_rows(root, rows, bad)
        arrays.update({f"{split}_{k}": v for k, v in r.items()})
        table[split] = {"answered_share": float(r["answered"].mean()), **regime_summary(r)}
        print(split, json.dumps({k: round(v, 3) if isinstance(v, float) else v
                                 for k, v in table[split].items()}), flush=True)
    np.savez(args.out / "reference_variants.npz", checkpoint="analytic only",
             summary=json.dumps(table), **arrays)
    print(f"wrote {args.out}")


# ---------------------------------------------------------------- table


def subset(r: dict, rows: np.ndarray, keep: np.ndarray) -> dict:
    """Row metrics `r` (at `rows`) restricted to the store rows `keep` (all present)."""
    pos = np.searchsorted(rows, keep)
    if not np.array_equal(rows[np.minimum(pos, len(rows) - 1)], keep):
        raise ValueError("some covered rows are missing from a run's row metrics")
    return {k: v[pos] for k, v in r.items() if k not in ("checkpoint", "rows")}


def fmt(x, digits=3) -> str:
    return "–" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{digits}f}"


def table(args) -> None:
    base = args.out
    coverage = json.loads((base / "coverage.json").read_text())
    lines = ["# Analytic-only baseline vs the anchored runs (architecture.md §7.18)", "",
             "The analytic-only baseline predicts every statistic from the linearised network "
             "(FC, FCD from 4 surrogate series, regional mean/SD/node strength/lag-1, skewness "
             "and kurtosis 0, FC moments of the 4 surrogate series' FC). It answers only rows with "
             "a stable fixed point and a valid answer (an invalid answer: a regional lag-1 "
             "autocorrelation outside [−1, 1], where the covariance solve failed or lost "
             "precision); all methods below are scored on exactly those rows. Where its "
             "FC is exactly 0 (uncoupled), 1−r is undefined and left out of its medians. MSE in z-scored "
             "units of the anchored store (raw CDF for the FCD); cost terms are medians over "
             "coupled (simulated mean FC > 0.05) and uncoupled rows.", ""]
    lines += ["## Coverage", "", "| split | rows | with an answer | invalid answer | unstable | "
              "none | no variance | step artefact |", "|---|---|---|---|---|---|---|---|"]
    for split, c in coverage.items():
        n = c["rows"]
        lines.append(f"| {split} | {n:,} | {c['covered']:,} ({c['covered'] / n:.1%}) | "
                     f"{c['invalid']:,} | "
                     f"{c['unstable'] / n:.1%} | {c['none'] / n:.1%} | {c['no_variance'] / n:.2%} | "
                     f"{c['integrator'] / n:.1%} |")
    cols = ["regional", "pairwise", "fcd", "fc_moments", "total", "r2_pairwise",
            "cost_corr_coupled", "cost_mean_coupled", "cost_ks_coupled",
            "cost_corr_uncoupled", "cost_mean_uncoupled", "cost_ks_uncoupled"]
    head = ("| method | regional | pairwise | FCD | FC moments | **total** | R² FC | coupled 1−r | "
            "coupled d | coupled KS | uncoupled 1−r | uncoupled d | uncoupled KS |")
    csv_rows = []
    for split in ("test", "val"):
        b = dict(np.load(base / f"row_metrics_{split}.npz"))
        covered = b["rows"]
        methods = {"**analytic only**": {k: v for k, v in b.items() if k not in ("checkpoint", "rows")}}
        rest = {}
        for run, label in RUNS.items():
            path = args.runs_root / run / f"row_metrics_{split}.npz"
            if not path.is_file():
                print(f"missing {path}: {run} left out")
                continue
            d = dict(np.load(path))
            methods[label] = subset(d, d["rows"], covered)
            outside = np.setdiff1d(d["rows"], covered)
            rest[label] = subset(d, d["rows"], outside)
        s0 = summarise_rows(methods["**analytic only**"])
        lines += ["", f"## {split.capitalize()}: rows with an analytic answer "
                  f"({len(covered):,} rows, {s0['rows_coupled']:,} coupled)", "", head,
                  "|" + "---|" * 13]
        for label, r in methods.items():
            s = summarise_rows(r)
            lines.append(f"| {label} | " + " | ".join(fmt(s.get(c)) for c in cols) + " |")
            csv_rows.append({"split": split, "rows": "answered", "method": label.strip("*"),
                             **{c: s.get(c) for c in cols}})
        if rest:
            n_out = len(next(iter(rest.values()))["coupled"])
            s1 = summarise_rows(next(iter(rest.values())))
            lines += ["", f"{split.capitalize()}, rows WITHOUT an analytic answer ({n_out:,} rows, "
                      f"{s1['rows_coupled']:,} coupled; the baseline has no prediction, the "
                      "working policy simulates them): the runs", "", head, "|" + "---|" * 13]
            for label, r in rest.items():
                s = summarise_rows(r)
                lines.append(f"| {label} | " + " | ".join(fmt(s.get(c)) for c in cols) + " |")
                csv_rows.append({"split": split, "rows": "no answer", "method": label,
                                 **{c: s.get(c) for c in cols}})
    # reference models: fitted sets
    comp = {"**analytic only**": dict(np.load(base / "comparison.npz"))}
    for run, label in RUNS.items():
        path = args.runs_root / run / "comparison.npz"
        if path.is_file():
            comp[label] = dict(np.load(path))
    models = (("mfm", "MFM"), ("fic", "FIC"), ("hopf", "Hopf"))
    lines += ["", "## Reference models at their published test fits (median 1−r / d / KS vs "
              "simulation repeat 0)", "",
              "| method | " + " | ".join(label for _, label in models) + " |",
              "|---|" + "---|" * len(models)]
    first = comp["**analytic only**"]
    lines.append("| noise floor (2nd simulation) | " + " | ".join(
        " / ".join(fmt(np.median(first[f"{m}_floor_{t}"]), 2) for t in TERMS)
        for m, _ in models) + " |")
    lines.append("| training average | " + " | ".join(
        " / ".join(fmt(np.median(first[f"{m}_reference_{t}"]), 2) for t in TERMS)
        for m, _ in models) + " |")
    for label, c in comp.items():
        lines.append(f"| {label} | " + " | ".join(
            " / ".join(fmt(np.median(c[f"{m}_model_{t}"]), 2) for t in TERMS)
            for m, _ in models) + " |")
    # regime call on the same rows
    bv = dict(np.load(base / "reference_variants.npz"))
    runs_v = {}
    for run, label in RUNS.items():
        path = args.runs_root / run / "reference_variants.npz"
        if path.is_file():
            runs_v[label] = dict(np.load(path))
    splits = [("synthetic_test", "synthetic test (20k rows)")] + [
        (f"{m}_{v}", f"{label} {vl}") for m, label in models
        for v, vl in (("r0", "fitted"), ("scrambled", "scrambled maps"), ("random", "random draws"))]
    lines += ["", "## Regime call (predicted mean FC > 0.05) on rows with an analytic answer: "
              "recall of coupled / uncoupled rows", "",
              "| split | answered | coupled rows | **analytic only** | " +
              " | ".join(runs_v) + " |", "|---|---|---|---|" + "---|" * len(runs_v)]
    for split, name in splits:
        r = {k[len(split) + 1:]: v for k, v in bv.items() if k.startswith(split + "_")}
        mask = r["answered"]
        s = regime_summary(r)
        cells = [f"{fmt(s['recall_coupled'], 2)} / {fmt(s['recall_uncoupled'], 2)}"]
        for label, d in runs_v.items():
            rr = {k[len(split) + 1:]: v for k, v in d.items() if k.startswith(split + "_")}
            if len(rr.get("true_mean_fc", [])) != len(mask):
                cells.append("–")
                continue
            if not np.allclose(rr["true_mean_fc"], r["true_mean_fc"], atol=1e-6):
                raise ValueError(f"{label}, {split}: not the baseline's rows (simulated mean FC "
                                 "differs)")
            rr["answered"] = mask
            q = regime_summary(rr)
            cells.append(f"{fmt(q['recall_coupled'], 2)} / {fmt(q['recall_uncoupled'], 2)}")
        lines.append(f"| {name} | {mask.mean():.1%} | {s['rows_coupled']:,} | " +
                     " | ".join(cells) + " |")
    args.table_out.mkdir(parents=True, exist_ok=True)
    (args.table_out / "analytic_baseline_table.md").write_text("\n".join(lines) + "\n")
    with open(args.table_out / "analytic_baseline_table.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["split", "rows", "method", *cols])
        w.writeheader()
        w.writerows(csv_rows)
    print("\n".join(lines))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("action", choices=("data", "table"))
    p.add_argument("--config", type=Path, default=Path("configs/training_data_anchored.yaml"))
    p.add_argument("--reference-config", type=Path, default=Path("configs/reference_eval_sinh.yaml"))
    p.add_argument("--out", type=Path, default=Path("outputs/report_sinh/analytic_only"))
    p.add_argument("--runs-root", type=Path, default=Path("outputs/report_sinh"))
    p.add_argument("--table-out", type=Path, default=Path("outputs/report_anchored"))
    args = p.parse_args()
    (data if args.action == "data" else table)(args)


if __name__ == "__main__":
    main()
