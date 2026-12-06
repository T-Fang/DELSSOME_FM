"""Report of the protocol fits (sim/protocol.py, architecture.md §7.19): the analytic CMA-ES
arms against the paper's Euler and DELSSOME arms, 1 vs 4 surrogates, the analytic cost's
accuracy on recorded children (the paper's Fig. 2), and run times.

    python scripts/fit_protocol_report.py [--allow-missing]
writes <output_dir>/report/{report.md, test_cost.png, test_cost_terms.{png,svg}, accuracy.png}
(test_cost_terms: the four procedures, total and each term, per model). Needs scipy and
matplotlib (delssome_fm_train).
"""

import argparse
from pathlib import Path

import numpy as np
from scipy import stats

from delssome_fm.config import ProtocolConfig, load_config
from delssome_fm.sim.protocol import SOURCES, STATUSES

MODELS = ("fic", "mfm", "hopf")
LABEL = {"fic": "FIC", "mfm": "MFM", "hopf": "Hopf"}
TERMS = ("1 - r", "d", "KS")
# The original runs' own times (training phase, Euler validation, test simulation; seconds, 1 CPU,
# torch on CPU), medians over the 50 seeds of each arm, from tzeng logs/CMAES/<model>/<trial>/
# <seed>_out.log ('Epoch k elapsed time' summed; 'Validation elapsed time'; the last simulation
# timing = the test). Euler = logs pFIC/trial1, pMFM/trial1, Hopf/trial1; DELSSOME = pFIC/trial3
# (written to params trial6, copied to trial3), pMFM/trial4, Hopf/trial2.
# outputs/analytic_speed/original_timing.py -> original_timing.md (2026-12-07).
ORIGINAL_S = {"fic": {"Euler": (89609.0, 856.0, 841.0), "DELSSOME": (55.0, 1124.0, 1167.0)},
              "mfm": {"Euler": (63324.0, 546.0, 588.0), "DELSSOME": (42.0, 791.0, 808.0)},
              "hopf": {"Euler": (390170.0, 3772.0, 238.0), "DELSSOME": (53.0, 3871.0, 245.0)}}
COLOURS = ("#257de0", "#f47230", "#00b894", "#f2a600")    # dataviz default slots 1-4
# test_cost_terms.png, in this order (analytic arms: 4 surrogates)
PROCEDURES = ("Analytic CMA-ES, Euler validation", "Analytic CMA-ES, analytic validation",
              "DELSSOME CMA-ES", "Euler CMA-ES")
SHORT = ("analytic,\nEuler\nvalidation", "analytic,\nanalytic\nvalidation", "DELSSOME", "Euler")


def load_runs(cfg: ProtocolConfig, model: str, s: int, allow_missing: bool) -> dict:
    d = cfg.output_dir / f"{model}_analytic{s}"
    rows, missing = [], []
    for k in range(cfg.n_seeds):
        p = d / f"seed{k:02d}.npz"
        if not p.is_file():
            missing.append(k)
            continue
        with np.load(p) as z:
            rows.append({f: z[f] for f in z.files})
    if missing and not allow_missing:
        raise FileNotFoundError(f"{d}: runs {missing} missing (--allow-missing for a partial report)")
    if not rows:
        return {"n": 0, "missing": missing}
    ok = [r for r in rows if int(r["failed_at"]) < 0]
    out = {"n": len(ok), "missing": missing, "failed": len(rows) - len(ok),
           "seed_index": np.array([k for k in range(cfg.n_seeds) if k not in missing])[
               [int(r["failed_at"]) < 0 for r in rows]]}
    for f in ("test_euler", "test_analytic", "train_s", "val_euler_s", "val_analytic_s", "test_s",
              "pick_euler", "pick_analytic"):
        out[f] = np.stack([np.asarray(r[f], float) for r in ok])
    src = np.stack([r["source"] for r in ok])
    out["simulated_share"] = (src == SOURCES.index("simulated")).mean()
    out["invalid_share"] = (src == SOURCES.index("invalid")).mean()
    st = np.stack([r["status"] for r in ok])
    out["status_share"] = {s_: float((st == i).mean()) for i, s_ in enumerate(STATUSES)}
    out["best_train"] = np.stack([np.nanmin(r["cost"].sum(axis=2)) for r in ok])
    return out


def describe(total: np.ndarray, euler: np.ndarray | None, recorded: np.ndarray | None = None) -> str:
    """n | mean (SD) | median | min | p vs the Euler arm under the same evaluator | p vs the
    recorded Euler arm (two-sample t-tests, as the paper)."""
    p = [stats.ttest_ind(total, e).pvalue if e is not None else float("nan") for e in (euler, recorded)]
    return (f"{len(total)} | {total.mean():.3f} ({total.std(ddof=1):.3f}) | {np.median(total):.3f} "
            f"| {total.min():.3f} | {p[0]:.2g} | {p[1]:.2g}")


def main() -> None:
    a = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    a.add_argument("--config", type=Path, default=Path("configs/fit_protocol.yaml"))
    a.add_argument("--allow-missing", action="store_true")
    args = a.parse_args()
    cfg = load_config(args.config, ProtocolConfig)
    out_dir = cfg.output_dir / "report"
    out_dir.mkdir(parents=True, exist_ok=True)
    md = ["# Analytic CMA-ES under the original DELSSOME protocol", "",
          "Test cost = (1 - r) + d + KS on the FIC-inversion test group, 3 Euler simulations at "
          "the test step. 'ours' = the pick re-simulated by our simulator (first of two "
          "evaluations); 'recorded' = the original's own test evaluation. p = two-sample t-test "
          "against the Euler arm, under our evaluator and as recorded (the paper's test).", ""]
    fig_data, terms_data = {}, {}
    for m in MODELS:
        exp = {arm: np.load(cfg.original_export_dir / f"{m}_{arm}.npz") for arm in ("euler", "delssome")}
        rt = {}
        for arm in ("euler", "delssome"):
            p = cfg.output_dir / "retest" / f"{m}_{arm}.npz"
            if p.is_file():
                rt[arm] = np.load(p)["cost"]
            elif not args.allow_missing:
                raise FileNotFoundError(p)
        runs = {s: load_runs(cfg, m, s, args.allow_missing) for s in (4, 1)}
        rec_e = exp["euler"]["test_cost"].sum(axis=1)
        ours_e = rt["euler"][:, 0].sum(axis=1) if "euler" in rt else None
        md += [f"## {LABEL[m]}", "", "| arm | evaluator | n | mean (SD) | median | min | p vs Euler (ours) | p vs Euler (recorded) |",
               "|---|---|---|---|---|---|---|---|"]
        md.append(f"| Euler CMA-ES (paper) | recorded | {describe(rec_e, None)} |")
        md.append(f"| DELSSOME CMA-ES (paper) | recorded | "
                  f"{describe(exp['delssome']['test_cost'].sum(axis=1), None, rec_e)} |")
        if ours_e is not None:
            md.append(f"| Euler CMA-ES (paper) | ours | {describe(ours_e, None)} |")
            floor = np.abs(rt["euler"][:, 0].sum(axis=1) - rt["euler"][:, 1].sum(axis=1))
            if "delssome" in rt:
                md.append(f"| DELSSOME CMA-ES (paper) | ours | "
                          f"{describe(rt['delssome'][:, 0].sum(axis=1), ours_e, rec_e)} |")
        boxes = {"Euler": ours_e, "DELSSOME": rt["delssome"][:, 0].sum(axis=1) if "delssome" in rt else None}
        for s in (4, 1):
            r = runs[s]
            if r["n"] == 0:
                continue
            for val in ("euler", "analytic"):
                t = r[f"test_{val}"].sum(axis=1)
                md.append(f"| analytic CMA-ES, {s} surrogate{'s' * (s > 1)}, {val} validation | ours | "
                          f"{describe(t, ours_e, rec_e)} |")
            boxes[f"analytic, {s} surr."] = r["test_euler"].sum(axis=1)
        fig_data[m] = boxes
        if runs[4]["n"] and "euler" in rt and "delssome" in rt:
            terms_data[m] = dict(zip(PROCEDURES, (runs[4]["test_euler"], runs[4]["test_analytic"],
                                                  rt["delssome"][:, 0], rt["euler"][:, 0])))
        md += ["", "Mean test cost terms (ours):", "",
               "| arm | " + " | ".join(TERMS) + " |", "|---|---|---|---|"]
        for name, c in (("Euler", rt.get("euler")), ("DELSSOME", rt.get("delssome"))):
            if c is not None:
                md.append(f"| {name} | " + " | ".join(f"{v:.3f}" for v in c[:, 0].mean(axis=0)) + " |")
        for s in (4, 1):
            for val in ("euler", "analytic"):
                if runs[s]["n"]:
                    md.append(f"| analytic {s}, {val} validation | " + " | ".join(
                        f"{v:.3f}" for v in runs[s][f"test_{val}"].mean(axis=0)) + " |")
        if ours_e is not None:
            md += ["", f"Noise of one test evaluation (ours, Euler picks evaluated twice): median "
                       f"|difference of totals| {np.median(floor):.3f}."]
        # 1 vs 4 surrogates, paired by seed (same start draw and CMA-ES random numbers)
        if runs[1]["n"] and runs[4]["n"]:
            common = np.intersect1d(runs[1]["seed_index"], runs[4]["seed_index"])
            pick = {s: np.searchsorted(runs[s]["seed_index"], common) for s in (1, 4)}
            md += ["", f"1 vs 4 surrogates, paired over {len(common)} seeds (1 minus 4):", "",
                   "| quantity | mean difference | SE | paired p |", "|---|---|---|---|"]
            for name, f in (("test total, Euler validation", lambda r: r["test_euler"].sum(axis=1)),
                            ("test total, analytic validation", lambda r: r["test_analytic"].sum(axis=1)),
                            ("best training cost (own estimate)", lambda r: r["best_train"])):
                dlt = f(runs[1])[pick[1]] - f(runs[4])[pick[4]]
                md.append(f"| {name} | {dlt.mean():+.3f} | {dlt.std(ddof=1) / np.sqrt(len(dlt)):.3f} "
                          f"| {stats.ttest_rel(f(runs[1])[pick[1]], f(runs[4])[pick[4]]).pvalue:.2g} |")
        # timing
        md += ["", "Run time per CMA-ES run (seconds, one CPU; median over runs):", "",
               "| arm | training phase | Euler validation | analytic validation | test |",
               "|---|---|---|---|---|"]
        for arm, (tr, va, te) in ORIGINAL_S[m].items():
            md.append(f"| original {arm} (torch; its logs, median of 50) | {tr:.0f} | {va:.0f} | - | {te:.0f} |")
        acc = cfg.output_dir / "accuracy" / f"{m}.npz"
        if acc.is_file():
            z = np.load(acc)
            if "euler_seconds" in z.files:
                per = float(z["euler_seconds"]) / len(z["index"])
                md.append(f"| our Euler (JAX, train dt; {per:.2f} s per child x 10,000) | "
                          f"{per * 1e4:.0f} | - | - | - |")
        for s in (4, 1):
            r = runs[s]
            if r["n"]:
                md.append(f"| analytic, {s} surrogate{'s' * (s > 1)} | {np.median(r['train_s']):.0f} | "
                          f"{np.median(r['val_euler_s']):.0f} | {np.median(r['val_analytic_s']):.0f} | "
                          f"{np.median(r['test_s']):.0f} |")
                md.append(f"|  (children simulated: {100 * r['simulated_share']:.2f}%, invalid "
                          f"{100 * r['invalid_share']:.2f}%; statuses "
                          + ", ".join(f"{k} {100 * v:.2f}%" for k, v in r["status_share"].items() if v)
                          + f"; failed runs {r['failed']}, missing {len(r['missing'])}) | | | | |")
        md.append("")
    # accuracy (Fig. 2 analogue)
    md += ["## Analytic cost vs the recorded Euler cost (the paper's Fig. 2)", "",
           "1000 children drawn from the 50 recorded Euler CMA-ES runs per model (train group; "
           "recorded cost = 3 Euler simulations at the train step). r = Pearson correlation over "
           "the children with an analytic answer. 'our Euler' = an independent 3-simulation "
           "evaluation by our simulator: the ceiling set by the recorded cost's own noise. "
           "Paper, DELSSOME on FIC: r = 0.97 (1 - r), 0.86 (d), 0.92 (KS).", "",
           "| model | map step | answered | 1 - r | d | KS, 1 surr. | KS, 4 surr. | total, 1 surr. "
           "| total, 4 surr. |", "|---|---|---|---|---|---|---|---|---|"]
    acc_fig = {}
    for m in MODELS:
        p = cfg.output_dir / "accuracy" / f"{m}.npz"
        if not p.is_file():
            continue
        z = np.load(p)
        rec = z["recorded"]
        for i, dt in enumerate(z["dts"]):
            ok = z[f"dt{i}_status"] == STATUSES.index("stable")
            ks1, ks4 = z[f"dt{i}_ks_each"][:, 0], z[f"dt{i}_ks_sum"]
            corr, mean = z[f"dt{i}_corr"], z[f"dt{i}_mean"]
            r_ = lambda x, y: np.corrcoef(x[ok], y[ok])[0, 1]   # noqa: E731
            md.append(f"| {LABEL[m]} | {1e3 * dt:g} ms | {ok.mean():.3f} | {r_(corr, rec[:, 0]):.3f} | "
                      f"{r_(mean, rec[:, 1]):.3f} | {r_(ks1, rec[:, 2]):.3f} | {r_(ks4, rec[:, 2]):.3f} | "
                      f"{r_(corr + mean + ks1, rec.sum(1)):.3f} | {r_(corr + mean + ks4, rec.sum(1)):.3f} |")
            if dt == max(z["dts"]) or len(z["dts"]) == 1:
                acc_fig[m] = (rec.sum(1)[ok], (corr + mean + ks4)[ok], dt)
        if "euler" in z.files:
            e = z["euler"]
            ok = np.isfinite(e.sum(1))
            r_ = lambda x, y: np.corrcoef(x[ok], y[ok])[0, 1]   # noqa: E731
            md.append(f"| {LABEL[m]} | our Euler | {ok.mean():.3f} | {r_(e[:, 0], rec[:, 0]):.3f} | "
                      f"{r_(e[:, 1], rec[:, 1]):.3f} | - | {r_(e[:, 2], rec[:, 2]):.3f} | - | "
                      f"{r_(e.sum(1), rec.sum(1)):.3f} |")
    (out_dir / "report.md").write_text("\n".join(md) + "\n")
    figures(fig_data, acc_fig, out_dir)
    terms_figure(terms_data, cfg, out_dir)
    print(f"{out_dir / 'report.md'}")


def terms_figure(terms_data: dict, cfg: ProtocolConfig, out_dir: Path) -> None:
    """test_cost_terms.png: the four procedures' test costs (our simulator, 3 simulations at the
    test step, one value per CMA-ES run), total and each term, one row per model."""
    if not terms_data:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    ink, grid = "#3d3d3d", "#e5e5e5"
    columns = ("total", "1 - r (FC pattern)", "d (mean FC difference)", "KS (FCD)")
    step = {m.name: m.train_dt for m in cfg.models}
    fig, axes = plt.subplots(len(terms_data), len(columns), figsize=(11.5, 2.7 * len(terms_data) + 0.8),
                             squeeze=False)
    rng = np.random.default_rng(0)
    for row, (m, arms) in enumerate(terms_data.items()):
        for col, title in enumerate(columns):
            ax = axes[row][col]
            for i, (name, c) in enumerate(arms.items()):
                v = c.sum(axis=1) if col == 0 else c[:, col - 1]
                ax.boxplot([v], positions=[i], widths=0.55, showfliers=False,
                           medianprops={"color": ink, "linewidth": 1.5},
                           boxprops={"color": ink, "linewidth": 1}, whiskerprops={"color": ink},
                           capprops={"color": ink})
                ax.scatter(i + rng.uniform(-0.17, 0.17, len(v)), v, s=11, color=COLOURS[i], alpha=0.85,
                           edgecolor="white", linewidth=0.5, zorder=3)
            ax.set_xticks(range(len(arms)), SHORT if row == len(terms_data) - 1 else [""] * len(arms),
                          color=ink, fontsize=7)
            ax.set_xlim(-0.6, len(arms) - 0.4)
            ax.yaxis.grid(True, color=grid)
            ax.set_axisbelow(True)
            if row == 0:
                ax.set_title(title, color=ink)
        axes[row][0].set_ylabel(f"{LABEL[m]}\ntest cost", color=ink)
    fig.legend([plt.Line2D([], [], linestyle="", marker="o", markersize=6, color=c) for c in COLOURS],
               PROCEDURES, loc="upper center", bbox_to_anchor=(0.5, 0.948), ncol=len(PROCEDURES),
               frameon=False, labelcolor=ink)
    steps = ", ".join(f"{LABEL[m]} {1e3 * step[m]:g} ms" for m in terms_data)
    fig.suptitle("Test cost of the picked parameters, 50 CMA-ES runs per procedure (our simulator, "
                 "3 simulations at the test step)\nanalytic CMA-ES: 4 surrogates; Euler validation "
                 f"step: {steps}", color=ink)
    fig.tight_layout(rect=(0, 0, 1, 0.945))
    for ext in ("png", "svg"):
        fig.savefig(out_dir / f"test_cost_terms.{ext}", dpi=170)
    plt.close(fig)


def figures(fig_data: dict, acc_fig: dict, out_dir: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    ink, grid = "#3d3d3d", "#e5e5e5"
    fig, axes = plt.subplots(1, len(fig_data), figsize=(3.4 * len(fig_data), 3.4), squeeze=False)
    rng = np.random.default_rng(0)
    for ax, (m, boxes) in zip(axes[0], fig_data.items()):
        names = [k for k, v in boxes.items() if v is not None]
        for i, k in enumerate(names):
            v = boxes[k]
            c = COLOURS[list(boxes).index(k) % len(COLOURS)]
            ax.boxplot([v], positions=[i], widths=0.5, showfliers=False,
                       medianprops={"color": ink, "linewidth": 1.5},
                       boxprops={"color": ink, "linewidth": 1}, whiskerprops={"color": ink},
                       capprops={"color": ink})
            ax.scatter(i + rng.uniform(-0.15, 0.15, len(v)), v, s=12, color=c, alpha=0.8,
                       edgecolor="white", linewidth=0.5, zorder=3)
        ax.set_xticks(range(len(names)), [n.replace(", ", "\n") for n in names], color=ink)
        ax.set_title(LABEL[m], color=ink)
        ax.yaxis.grid(True, color=grid)
        ax.set_axisbelow(True)
    axes[0][0].set_ylabel("test cost (1 - r) + d + KS", color=ink)
    fig.suptitle("Test cost of the picked parameters (our simulator, 3 simulations)", color=ink)
    fig.tight_layout()
    fig.savefig(out_dir / "test_cost.png", dpi=150)
    plt.close(fig)
    if not acc_fig:
        return
    fig, axes = plt.subplots(1, len(acc_fig), figsize=(3.3 * len(acc_fig), 3.3), squeeze=False)
    for ax, (m, (rec, ana, dt)) in zip(axes[0], acc_fig.items()):
        ax.scatter(rec, ana, s=6, color=COLOURS[0], alpha=0.5, edgecolor="none")
        lo, hi = min(rec.min(), ana.min()), max(rec.max(), ana.max())
        ax.plot([lo, hi], [lo, hi], color="#9c9c9c", linewidth=1)
        ax.set_title(f"{LABEL[m]}: r = {np.corrcoef(rec, ana)[0, 1]:.3f}", color=ink)
        ax.set_xlabel("recorded Euler cost (3 simulations)", color=ink)
        ax.yaxis.grid(True, color=grid)
        ax.set_axisbelow(True)
    axes[0][0].set_ylabel("analytic cost (4 surrogates)", color=ink)
    fig.suptitle("Analytic vs Euler cost of recorded CMA-ES children (map at the train step)", color=ink)
    fig.tight_layout()
    fig.savefig(out_dir / "accuracy.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
