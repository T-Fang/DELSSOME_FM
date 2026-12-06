"""PNC E/I figures in MATLAB, as the original pFIC / DELSSOME figures (user request 2026-12-07):
exports scripts/pnc_ei_report.py's regional E/I (report_data.npz) with its statistics (age_stats,
cog_stats: the original analysis_PNC.py's) to report_data.mat, then runs
scripts/matlab/pnc_ei_plots.m (figure list in its header): E/I vs age (pFIC figure 4B style),
paired high/low box plots (5C), DK68 maps on the inflated fsaverage surface with Yeo 7-network
boundaries, black medial wall and silver grey for FDR q >= 0.05 (4C, 5D; adapted from
lifespan_EI's vis_DK68_param_with_mask), and the arms' regional effects against the original
Euler arm.

These maps are drawn by MATLAB itself (trisurf). The freeview versions on the fsLR-164k surface,
as the paper maps, come from the report_data.mat this writes:
    bash scripts/matlab/render_freeview_maps.sh <report_data.mat> <out_dir> [map ...]

    delssome_fm_train/bin/python scripts/pnc_ei_figures.py [--tag T] [--arms ours_sim ours_apick orig_trial3 orig_trial2]
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy.io import savemat

REPO = Path("/home/ftian/storage/projects/DELSSOME-FM")
REPORT = REPO / "outputs/fit_protocol_pnc/report"
MATLAB = Path("/apps/matlab/R2025b/bin/matlab")
LABELS = {"ours_sim": "Analytic CMA-ES (ours), 6-ms Euler validation",
          "ours_fp": "Analytic CMA-ES (ours), 6-ms Euler validation, fixed-point E/I",
          "ours_apick": "Analytic CMA-ES (ours), analytic validation",
          "orig_trial1": "Original DELSSOME CMA-ES (trial1)",
          "orig_trial2": "Original Euler CMA-ES (trial2)",
          "orig_trial3": "Original DELSSOME CMA-ES (trial3)",
          "orig_trial4": "Original DELSSOME CMA-ES, network validation (trial4)"}
REFERENCE = "orig_trial2"


def export(data, arms: list[str], path: Path) -> None:
    sys.path.insert(0, str(REPO / "scripts"))
    from pnc_ei_report import age_stats, cog_stats
    out = {"age": data["age"][:, None], "arms": np.array(arms, dtype=object),
           "labels": np.array([LABELS[a] for a in arms], dtype=object), "reference": REFERENCE}
    for a in arms:
        ag = age_stats(data[f"{a}_age"], data["age"])
        cg = cog_stats(data[f"{a}_high"], data[f"{a}_low"])
        if "slope" not in ag or "d" not in cg:
            raise SystemExit(f"{a}: too few complete groups (age {ag['n']}, cognition {cg['n']})")
        out[a] = {"ei_age": data[f"{a}_age"], "ei_high": data[f"{a}_high"], "ei_low": data[f"{a}_low"],
                  "mean_ei": np.nanmean(data[f"{a}_age"], axis=0)[:, None],
                  "slope": ag["slope"][:, None], "q_age": ag["q"][:, None], "r_age": ag["r"],
                  "p_age": ag["p"], "sig_age": ag["sig"], "d": cg["d"][:, None], "q_cog": cg["q"][:, None],
                  "t_cog": cg["t"], "p_cog": cg["p"], "sig_cog": cg["sig"], "low_higher": cg["low_higher"],
                  "n_cog": cg["n"]}
    savemat(path, out)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--tag", default="")
    p.add_argument("--arms", nargs="+", default=["ours_sim", "ours_apick", "orig_trial3", REFERENCE])
    args = p.parse_args()
    unknown = [a for a in args.arms if a not in LABELS]
    if unknown:
        raise SystemExit(f"unknown arms {unknown}; expected some of {list(LABELS)}")
    if not os.environ.get("CBIG_CODE_DIR"):
        raise SystemExit("CBIG_CODE_DIR is not set (the maps need CBIG's MATLAB utilities)")

    mat = REPORT / f"report_data{args.tag}.mat"
    export(np.load(REPORT / f"report_data{args.tag}.npz"), args.arms, mat)
    out = REPORT / f"figures{args.tag}"
    cmd = f"addpath('{REPO / 'scripts/matlab'}'); pnc_ei_plots('{mat}', '{out}')"
    print(f"wrote {mat}\nrunning MATLAB: {cmd}", flush=True)
    res = subprocess.run([str(MATLAB), "-batch", cmd], capture_output=True, text=True)
    print(res.stdout)
    if res.returncode != 0:
        raise SystemExit(f"MATLAB failed (exit {res.returncode}):\n{res.stderr}")


if __name__ == "__main__":
    main()
