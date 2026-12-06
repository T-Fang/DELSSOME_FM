"""PNC E/I replication report: our analytic CMA-ES fits (scripts/fit_protocol_pnc.py) against
the original pFIC arms (tzeng DELSSOME_plus/params/pFIC_PNC/<cohort>/trial<k>/.../EI_ratio/
seed5.pth: trial1 DELSSOME, trial2 Euler, trial3 DELSSOME (predictor 30 epochs), trial4
DELSSOME validated by its network), with the original's statistics (analysis/analysis_PNC.py,
analysis_utils.py):

    age        Pearson r of the group's mean cortical E/I with its validation subjects' mean
               age (years), 29 groups; per region a linear regression on age, one-sided
               (slope < 0), Benjamini-Hochberg FDR
    cognition  paired t-test (two-sided) of mean E/I, high vs low overall accuracy, 14 pairs;
               per region likewise + FDR; Cohen's d = mean(low - high) / SD(low - high), ddof 0

Our arms: E/I simulated (3 runs at 0.5 ms, as the original) and at the fixed point for the pick
by 6-ms Euler validation (the original's rule), and the fixed-point E/I of the pick by analytic
validation (AnalyticPick; for groups whose 6-ms validation is uninformative, DEGENERATE).

Needs torch (delssome_fm_train) for the original .pth files.

    python scripts/pnc_ei_report.py [--tag T] [--allow-missing]
"""

import argparse
from pathlib import Path

import matplotlib
import numpy as np
from scipy import stats

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO = Path("/home/ftian/storage/projects/DELSSOME-FM")
OURS = REPO / "outputs/fit_protocol_pnc"
DEGENERATE = 1.5            # a group's 6-ms validation is uninformative if every candidate is above
ORIG = Path("/mnt/nas/CSC21/Yeolab/Users/tzeng/Python/DELSSOME_plus")
TRIALS = {1: "DELSSOME", 2: "Euler", 3: "DELSSOME (predictor 30 epochs)", 4: "DELSSOME, network validation"}
N_AGE, N_COG = 29, 14
COLOURS = ("#257de0", "#f47230")    # dataviz default slots 1-2


def age_of(g: int) -> float:
    return float(np.loadtxt(ORIG / "input/PNC/age_group" / str(g) / "validation_subject_age.txt").mean()) / 12


def load_orig(trial: int, cohort: str, g: int) -> np.ndarray | None:
    sub = f"age_group/trial{trial}/group{g}" if cohort == "age" else \
        f"overall_acc_group/trial{trial}/{cohort}/group{g}"
    f = ORIG / "params/pFIC_PNC" / sub / "EI_ratio/seed5.pth"
    if not f.is_file():
        return None
    import torch    # lazy: scripts/pnc_ei_figures.py imports this module's statistics without torch
    return torch.load(f, weights_only=True, map_location="cpu")["ei_ratio"].squeeze().double().numpy()


def load_ours(cohort: str, g: int, tag: str, field: str) -> np.ndarray | None:
    f = OURS / f"{cohort}{tag}" / f"group{g:02d}.npz"
    return np.load(f)[field] if f.is_file() else None


class AnalyticPick:
    """Our fits with the pick by ANALYTIC validation instead of 6-ms Euler validation: the
    generation best (over runs x generations) with the lowest val_analytic total, its E/I at
    the linearised network's fixed point on SC_EI (status at test_dt; NaN unless stable). The
    E/I needs no simulation: the fixed point gives the simulated E/I (report section 'Our runs')."""

    def __init__(self):
        from delssome_fm.config import ProtocolConfig, load_config
        from delssome_fm.sim import protocol
        from delssome_fm.sim.linear import LinearModel
        from delssome_fm.spec.compile import compile_card
        from delssome_fm.spec.reference import load_reference
        self.P = protocol
        self.cfg = load_config(REPO / "configs/fit_protocol_pnc.yaml", ProtocolConfig)
        self.model = self.cfg.models[protocol.model_index(self.cfg, "fic")]
        self.lm = LinearModel(compile_card(load_reference("fic")))

    def __call__(self, cohort: str, g: int, tag: str) -> np.ndarray | None:
        from delssome_fm.data.empirical import read_csv_array
        from delssome_fm.sim.integrate import rescale_sc
        f = OURS / f"{cohort}{tag}" / f"group{g:02d}.npz"
        if not f.is_file():
            return None
        z, P = np.load(f), self.P
        d = self.cfg.original_input_dir / (f"age_group/{g}" if cohort == "age"
                                           else f"overall_acc_group/{cohort}/{g}")
        r, e = np.unravel_index(np.nanargmin(z["val_analytic"].sum(axis=2)), z["val_analytic"].shape[:2])
        vec = P.expand(z["val_coefs"][r, e], P.design_matrix(self.cfg, d))[0]
        sc = np.asarray(rescale_sc(read_csv_array(d / "SC_EI.csv", (68, 68))), np.float64)
        ti = P._theta("fic", vec, sc)
        if ti is None:
            return np.full(68, np.nan)
        lin = self.lm.linearise(P.start_state(self.model), ti[0], ti[1], sc, self.model.test_dt)
        return lin.rest[:, 0] / lin.rest[:, 1] if lin.status == "stable" else np.full(68, np.nan)


def collect(get) -> dict[str, np.ndarray]:
    """get(cohort, g) -> (68,) or None -> regional E/I per cohort, NaN rows where missing."""
    out = {}
    for c, n in (("age", N_AGE), ("high", N_COG), ("low", N_COG)):
        rows = [get(c, g) for g in range(1, n + 1)]
        out[c] = np.stack([r if r is not None else np.full(68, np.nan) for r in rows])
    return out


def age_stats(ei: np.ndarray, age: np.ndarray) -> dict:
    ok = np.isfinite(ei).all(axis=1)
    if ok.sum() < 3:
        return {"n": int(ok.sum())}
    r, p = stats.pearsonr(ei[ok].mean(axis=1), age[ok])
    res = [stats.linregress(age[ok], ei[ok, i], alternative="less") for i in range(ei.shape[1])]
    slope = np.array([x.slope for x in res])
    q = stats.false_discovery_control(np.array([x.pvalue for x in res]))
    return {"n": int(ok.sum()), "r": r, "p": p, "sig": int((q < 0.05).sum()), "q": q, "slope": slope,
            "slope_range": (slope.min(), slope.max())}


def cog_stats(high: np.ndarray, low: np.ndarray) -> dict:
    ok = np.isfinite(high).all(axis=1) & np.isfinite(low).all(axis=1)
    if ok.sum() < 3:
        return {"n": int(ok.sum())}
    h, lo = high[ok], low[ok]
    t, p = stats.ttest_rel(h.mean(axis=1), lo.mean(axis=1))
    q = stats.false_discovery_control(np.array([stats.ttest_rel(h[:, i], lo[:, i]).pvalue
                                                 for i in range(h.shape[1])]))
    diff = lo - h
    d = diff.mean(axis=0) / diff.std(axis=0)
    return {"n": int(ok.sum()), "t": t, "p": p, "sig": int((q < 0.05).sum()), "q": q, "d": d,
            "d_range": (d.min(), d.max()), "low_minus_high": float(diff.mean()),
            "low_higher": int((lo.mean(axis=1) > h.mean(axis=1)).sum())}


def corr(a: np.ndarray, b: np.ndarray) -> float:
    ok = np.isfinite(a) & np.isfinite(b)
    return float(np.corrcoef(a[ok], b[ok])[0, 1]) if ok.sum() > 2 else float("nan")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--tag", default="")
    p.add_argument("--allow-missing", action="store_true")
    args = p.parse_args()

    age = np.array([age_of(g) for g in range(1, N_AGE + 1)])
    arms = {"analytic CMA-ES (ours), simulated E/I": collect(lambda c, g: load_ours(c, g, args.tag, "ei")),
            "analytic CMA-ES (ours), fixed-point E/I": collect(lambda c, g: load_ours(c, g, args.tag, "analytic_ei")),
            "analytic CMA-ES (ours), pick by analytic validation, fixed-point E/I":
                collect(lambda c, g, pick=AnalyticPick(): pick(c, g, args.tag))}
    n_ours = {c: int(np.isfinite(v).all(axis=1).sum()) for c, v in arms[next(iter(arms))].items()}
    if not args.allow_missing and (n_ours["age"] < N_AGE or n_ours["high"] < N_COG or n_ours["low"] < N_COG):
        raise SystemExit(f"our groups missing (found {n_ours}); use --allow-missing for a partial report")
    for k, name in TRIALS.items():
        arms[f"original trial{k}: {name}"] = collect(lambda c, g, k=k: load_orig(k, c, g))

    res = {name: (age_stats(v["age"], age), cog_stats(v["high"], v["low"])) for name, v in arms.items()}
    euler = arms["original trial2: Euler"]
    ours = arms["analytic CMA-ES (ours), simulated E/I"]

    md = ["# PNC: can the analytic CMA-ES replicate the original pFIC E/I findings?", "",
          f"Our groups present: {n_ours}. Statistics as the original's analysis_PNC.py "
          "(script docstring).", "",
          "## Age (29 groups)", "",
          "| arm | groups | r (mean E/I vs age) | p | regions with slope < 0 (FDR q < 0.05) | slope range (per year) |",
          "|---|---|---|---|---|---|"]
    for name, (a, _) in res.items():
        if "r" in a:
            md.append(f"| {name} | {a['n']} | {a['r']:.3f} | {a['p']:.2g} | {a['sig']} / 68 | "
                      f"{a['slope_range'][0]:.4f} to {a['slope_range'][1]:.4f} |")
        else:
            md.append(f"| {name} | {a['n']} | - | - | - | - |")
    md += ["", "## Cognition (14 pairs of high and low overall accuracy)", "",
           "| arm | pairs | mean E/I low - high | pairs with low > high | t | p | regions (FDR q < 0.05) | Cohen's d range (low - high) |",
           "|---|---|---|---|---|---|---|---|"]
    for name, (_, c) in res.items():
        if "t" in c:
            md.append(f"| {name} | {c['n']} | {c['low_minus_high']:+.4f} | {c['low_higher']} | {c['t']:.2f} | "
                      f"{c['p']:.2g} | {c['sig']} / 68 | {c['d_range'][0]:.2f} to {c['d_range'][1]:.2f} |")
        else:
            md.append(f"| {name} | {c['n']} | - | - | - | - | - | - |")
    md += ["", "## Agreement with the original Euler arm (trial2)", "",
           "| arm | group mean E/I r (29 age + 28 cognition groups) | regional age-slope map r | regional Cohen's d map r |",
           "|---|---|---|---|"]
    ref_mean = np.concatenate([euler[c].mean(axis=1) for c in ("age", "high", "low")])
    for name, v in arms.items():
        if name == "original trial2: Euler":
            continue
        m = np.concatenate([v[c].mean(axis=1) for c in ("age", "high", "low")])
        a, c = res[name]
        sa = corr(a["slope"], res["original trial2: Euler"][0]["slope"]) if "slope" in a else float("nan")
        sd = corr(c["d"], res["original trial2: Euler"][1]["d"]) if "d" in c else float("nan")
        md.append(f"| {name} | {corr(m, ref_mean):.3f} | {sa:.3f} | {sd:.3f} |")

    # run facts of ours
    files = sorted((OURS / f"age{args.tag}").glob("group*.npz")) + \
        sorted((OURS / f"high{args.tag}").glob("group*.npz")) + sorted((OURS / f"low{args.tag}").glob("group*.npz"))
    if files:
        Z = [np.load(f) for f in files]
        train = np.array([z["train_s"].sum() for z in Z])
        val = np.array([np.nansum(z["val_euler_s"]) for z in Z])
        red = np.array([z["n_redrawn"].sum() for z in Z])
        failed = sum(int((z["failed_at"] >= 0).sum()) for z in Z)
        nvalid = np.array([int(z["ei_n_valid"]) for z in Z])
        degenerate = [f"{f.parent.name} {int(z['group'])}" for f, z in zip(files, Z)
                      if np.nanmin(z["val_euler"].sum(axis=2)) > DEGENERATE]
        md += ["", "## Our runs", "",
               f"{len(Z)} groups x 5 runs: training {np.median(train):.0f} s per group (median; "
               f"{np.median(train) / 5:.0f} s per run), Euler validation {np.median(val):.0f} s; children "
               f"redrawn per group median {np.median(red):.0f} (max {red.max()}); failed runs {failed}; "
               f"E/I simulations not diverged: {np.bincount(nvalid, minlength=4).tolist()} groups with 0/1/2/3. "
               f"Simulated vs fixed-point E/I (group means): r {corr(np.concatenate([ours[c].mean(axis=1) for c in ('age', 'high', 'low')]), np.concatenate([arms['analytic CMA-ES (ours), fixed-point E/I'][c].mean(axis=1) for c in ('age', 'high', 'low')])):.3f}. "
               f"Groups whose every validated candidate has a 6-ms Euler validation total > {DEGENERATE} "
               f"(the 6-ms simulation sits in a high-activity state, architecture.md): {len(degenerate)} "
               f"({', '.join(degenerate)})."]

    out = OURS / "report"
    out.mkdir(parents=True, exist_ok=True)
    # regional E/I of every arm for scripts/pnc_ei_figures.py
    keys = dict(zip(arms, ["ours_sim", "ours_fp", "ours_apick"] + [f"orig_trial{k}" for k in TRIALS]))
    np.savez(out / f"report_data{args.tag}.npz", age=age, arms=np.array(list(keys.values())),
             names=np.array(list(keys)),
             **{f"{keys[name]}_{c}": v[c] for name, v in arms.items() for c in ("age", "high", "low")})
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for (name, v), col, lab in ((("e", euler), COLOURS[1], "original Euler (trial2)"),
                                (("o", ours), COLOURS[0], "analytic CMA-ES (ours)")):
        m = v["age"].mean(axis=1)
        ax[0].scatter(age, m, s=18, color=col, label=lab)
        ok = np.isfinite(m)
        if ok.sum() > 2:
            b = np.polyfit(age[ok], m[ok], 1)
            ax[0].plot(age[ok], np.polyval(b, age[ok]), color=col, lw=2)
    ax[0].set_xlabel("mean age of the validation subjects (years)")
    ax[0].set_ylabel("mean cortical E/I ratio")
    ax[0].legend(frameon=False)
    for k, (v, col, lab) in enumerate(((euler, COLOURS[1], "original Euler"), (ours, COLOURS[0], "ours"))):
        h, lo = v["high"].mean(axis=1), v["low"].mean(axis=1)
        for i in range(N_COG):
            ax[1].plot([2 * k, 2 * k + 1], [h[i], lo[i]], color=col, lw=1, alpha=0.6, marker="o", ms=4)
    ax[1].set_xticks([0, 1, 2, 3], ["high", "low", "high", "low"])
    ax[1].set_xlabel("original Euler (orange) | ours (blue): overall accuracy group")
    ax[1].set_ylabel("mean cortical E/I ratio")
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out / f"pnc_ei{args.tag}.png", dpi=150)
    md += ["", f"Figure: `{out / f'pnc_ei{args.tag}.png'}`; regional arrays: "
           f"`{out / f'report_data{args.tag}.npz'}` (figures: scripts/pnc_ei_figures.py)", ""]
    text = "\n".join(md)
    (out / f"report{args.tag}.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
