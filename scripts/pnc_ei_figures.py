"""PNC E/I figures (user request 2026-12-07): the age and cognition effects of our analytic CMA-ES
fits next to the original Euler arm, from scripts/pnc_ei_report.py's report_data.npz and with its
statistics (age_stats, cog_stats: the original analysis_PNC.py's).

    pnc_age_scatter.png    mean cortical E/I of each age group vs its validation subjects' mean age
    pnc_age_maps.png       regional age slope of E/I on the inflated fsaverage5 surface
    pnc_cog_box.png        mean E/I of the 14 high / low overall-accuracy pairs (paired)
    pnc_cog_maps.png       regional Cohen's d (low - high)
    pnc_mean_ei_maps.png   regional E/I averaged over the 29 age groups
    pnc_agreement.png      regional age slope and Cohen's d, ours vs the original Euler arm

Maps grey out the medial wall and regions with FDR q >= 0.05. Regions are DK68 in
assets/yeo7_dk68.csv's order (the original's: lh then rh, aparc without unknown and corpus
callosum), drawn from FreeSurfer's fsaverage5 aparc annotation. The mesh needs nibabel, which
only the delssome_fm env has, so it is cached once:

    delssome_fm/bin/python scripts/pnc_ei_figures.py --mesh          # writes fsaverage5_dk68.npz
    delssome_fm_train/bin/python scripts/pnc_ei_figures.py [--tag T] [--arms ours_sim ours_apick orig_trial2]
"""

import argparse
import csv
import os
import sys
from pathlib import Path

import numpy as np

REPO = Path("/home/ftian/storage/projects/DELSSOME-FM")
REPORT = REPO / "outputs/fit_protocol_pnc/report"
MESH = REPORT / "fsaverage5_dk68.npz"
FS = Path(os.environ.get("FREESURFER_HOME", "/apps/freesurfer/7.4.1")) / "subjects/fsaverage5"

LABELS = {"ours_sim": "Analytic CMA-ES (ours), 6-ms Euler validation",
          "ours_fp": "Analytic CMA-ES (ours), 6-ms Euler validation, fixed-point E/I",
          "ours_apick": "Analytic CMA-ES (ours), analytic validation",
          "orig_trial1": "Original DELSSOME (trial1)",
          "orig_trial2": "Original Euler CMA-ES (trial2)",
          "orig_trial3": "Original DELSSOME (trial3)",
          "orig_trial4": "Original DELSSOME, network validation (trial4)"}
REFERENCE = "orig_trial2"
# dataviz reference palette: categorical slots fixed per arm (colour follows the arm, as in
# pnc_ei_report.py's figure: ours blue, original Euler orange), blue ramp 100-700, inks
COLOURS = {"ours_sim": "#257de0", "orig_trial2": "#f47230", "ours_apick": "#00b894", "ours_fp": "#f2a600",
           "orig_trial1": "#ee7fac", "orig_trial3": "#008a17", "orig_trial4": "#6a4ce2"}
RAMP = ("#cce3fd", "#b6d5f8", "#9dc8f7", "#84b9f3", "#6aabf1", "#519ced", "#338ced", "#257de0",
        "#2370cd", "#1b64be", "#1757ac", "#0f4a96", "#0e3d7e")
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
WALL = (np.array([0xd9, 0xd9, 0xd9]) / 255, np.array([0xbd, 0xbd, 0xbd]) / 255)   # gyri, sulci
VIEWS = (("lh", "lateral"), ("lh", "medial"), ("rh", "medial"), ("rh", "lateral"))


# ---------------------------------------------------------------- mesh (nibabel, delssome_fm env)

def build_mesh() -> None:
    from nibabel.freesurfer import read_annot, read_geometry, read_morph_data
    names = [r["name"] for r in csv.DictReader(open(REPO / "assets/yeo7_dk68.csv"))]
    if len(names) != 68:
        raise ValueError(f"assets/yeo7_dk68.csv: expected 68 regions, found {len(names)}")
    out = {}
    for h in ("lh", "rh"):
        coords, faces = read_geometry(FS / f"surf/{h}.inflated")
        lab, _, annot_names = read_annot(FS / f"label/{h}.aparc.annot")
        annot_names = [n.decode() for n in annot_names]
        region = np.full(len(coords), -1, np.int16)
        for i, n in enumerate(names):
            if n.startswith(h + "."):
                if n[3:] not in annot_names:
                    raise ValueError(f"{n}: not in {h}.aparc.annot ({annot_names})")
                hit = lab == annot_names.index(n[3:])
                if not hit.any():
                    raise ValueError(f"{n}: no vertex in {h}.aparc.annot")
                region[hit] = i
        out[f"{h}_coords"] = coords.astype(np.float32)
        out[f"{h}_faces"] = faces.astype(np.int32)
        out[f"{h}_region"] = region
        out[f"{h}_sulc"] = read_morph_data(FS / f"surf/{h}.sulc").astype(np.float32)
    MESH.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(MESH, **out)
    print(f"wrote {MESH}: " + ", ".join(f"{h} {len(out[h + '_coords'])} vertices, "
                                       f"{int((out[h + '_region'] >= 0).sum())} in DK68" for h in ("lh", "rh")))


# ---------------------------------------------------------------- surface renderer (matplotlib)

def extent(mesh) -> tuple[float, float]:
    """Half-widths (anterior-posterior, inferior-superior) that hold every view of both hemispheres."""
    c = [mesh[f"{h}_coords"] for h in ("lh", "rh")]
    return (max(np.ptp(x[:, 1]) for x in c) / 2 * 1.03, max(np.ptp(x[:, 2]) for x in c) / 2 * 1.05)


def draw_view(ax, mesh, h: str, view: str, colour, half: tuple[float, float]) -> None:
    """One hemisphere view, orthographic, back faces culled, far faces first (painter's
    algorithm), Lambertian shading; colour(region (F,), sulc (F,)) -> (F, 3) RGB."""
    from matplotlib.collections import PolyCollection
    v, f = mesh[f"{h}_coords"].astype(np.float64), mesh[f"{h}_faces"]
    # camera on -x for the left lateral and the right medial view
    side = -1.0 if (h == "lh") == (view == "lateral") else 1.0
    forward = np.array([-side, 0.0, 0.0])
    right = np.cross(forward, [0.0, 0.0, 1.0])
    v = v - (v.min(axis=0) + v.max(axis=0)) / 2
    tri = v[f]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    keep = n @ -forward > 0
    order = np.argsort(-(tri.mean(axis=1) @ forward)[keep])
    lab = mesh[f"{h}_region"][f]
    region = np.where((lab[:, 0] == lab[:, 1]) | (lab[:, 0] == lab[:, 2]), lab[:, 0], lab[:, 1])
    sulc = mesh[f"{h}_sulc"][f].mean(axis=1)
    light = -forward + np.array([0.0, 0.3, 0.6])
    light /= np.linalg.norm(light)
    shade = 0.72 + 0.28 * np.clip(n @ light, 0, 1)
    rgb = np.clip(colour(region, sulc) * shade[:, None], 0, 1)
    xy = np.stack([v @ right, v[:, 2]], axis=-1)[f]
    pc = PolyCollection(xy[keep][order], facecolors=rgb[keep][order], edgecolors="face",
                        linewidths=0.15, antialiased=True, rasterized=True)
    ax.add_collection(pc)
    ax.set_xlim(-half[0], half[0])
    ax.set_ylim(-half[1], half[1])
    ax.set_aspect("equal")
    ax.axis("off")


def map_colour(values: np.ndarray, show: np.ndarray, cmap, norm):
    rgba = cmap(norm(values))[:, :3]

    def colour(region, sulc):
        out = np.where((sulc > 0)[:, None], WALL[1], WALL[0])
        ok = region >= 0
        ok[ok] = show[region[ok]] & np.isfinite(values[region[ok]])
        out[ok] = rgba[region[ok]]
        return out
    return colour


def brain_rows(path: Path, mesh, rows: list[tuple[str, np.ndarray, np.ndarray]], cmap, norm,
               cbar_label: str, title: str) -> None:
    """rows: (label, values (68,), show (68,) bool); one row of four views each, shared scale.
    Axes placed in inches: title, then per row a label line and the four views, then the view
    names and the colour bar."""
    import matplotlib.pyplot as plt
    half = extent(mesh)
    W, title_h, label_h, names_h, bar_h = 10.0, 0.45, 0.28, 0.3, 0.85
    pw = W / 4
    ph = pw * half[1] / half[0]
    H = title_h + len(rows) * (label_h + ph) + names_h + bar_h
    fig = plt.figure(figsize=(W, H))
    y = H - title_h
    for label, values, show in rows:
        colour = map_colour(values, show, cmap, norm)
        fig.text(0.1 / W, (y - label_h / 2) / H, label, fontsize=9, color=INK, va="center")
        y -= label_h + ph
        for c, (h, view) in enumerate(VIEWS):
            ax = fig.add_axes((c * pw / W, y / H, pw / W, ph / H))
            draw_view(ax, mesh, h, view, colour, half)
    for c, (h, view) in enumerate(VIEWS):
        fig.text((c + 0.5) * pw / W, (y - 0.12) / H, f"{'left' if h == 'lh' else 'right'} {view}",
                 fontsize=8, color=INK2, ha="center", va="top")
    cax = fig.add_axes((0.3, (bar_h - 0.3) / H, 0.4, 0.13 / H))
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="horizontal")
    cb.set_label(cbar_label, color=INK2, fontsize=8)
    cb.outline.set_edgecolor(AXIS)
    cax.tick_params(colors=INK2, labelsize=8)
    fig.text(0.1 / W, (H - title_h / 2) / H, title, fontsize=10, color=INK, va="center")
    fig.savefig(path, dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------- statistics plots

def style(ax) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.xaxis.label.set_color(INK2)
    ax.yaxis.label.set_color(INK2)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def fmt_p(p: float) -> str:
    return f"{p:.2g}" if p >= 1e-3 else f"{p:.1e}"


def age_scatter(path, arms, data, colours, res) -> None:
    import matplotlib.pyplot as plt
    from scipy import stats
    age = data["age"]
    fig, axes = plt.subplots(1, len(arms), figsize=(3.4 * len(arms), 3.2), sharey=True, squeeze=False)
    for ax, arm in zip(axes[0], arms):
        m = data[f"{arm}_age"].mean(axis=1)
        ok = np.isfinite(m)
        x, y = age[ok], m[ok]
        fit = stats.linregress(x, y)
        xs = np.linspace(x.min(), x.max(), 100)
        se = np.sqrt(np.sum((y - fit.intercept - fit.slope * x) ** 2) / (len(x) - 2)) * \
            np.sqrt(1 / len(x) + (xs - x.mean()) ** 2 / np.sum((x - x.mean()) ** 2))
        band = stats.t.ppf(0.975, len(x) - 2) * se
        ax.fill_between(xs, fit.intercept + fit.slope * xs - band, fit.intercept + fit.slope * xs + band,
                        color=colours[arm], alpha=0.15, lw=0)
        ax.plot(xs, fit.intercept + fit.slope * xs, color=colours[arm], lw=2)
        ax.scatter(x, y, s=22, color=colours[arm], edgecolor="white", linewidth=0.8, zorder=3)
        a = res[arm][0]
        ax.text(0.97, 0.96, f"r = {a['r']:.2f}, p = {fmt_p(a['p'])}\n{a['sig']} of 68 regions decline",
                transform=ax.transAxes, ha="right", va="top", fontsize=8, color=INK)
        ax.set_title(wrap(LABELS[arm]), fontsize=9, color=INK, loc="left")
        ax.set_xlabel("mean age of the group (years)")
        style(ax)
    axes[0, 0].set_ylabel("mean cortical E/I ratio")
    fig.suptitle("E/I falls with age (29 overlapping age groups)", fontsize=10, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def cog_box(path, arms, data, colours, res) -> None:
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(arms), figsize=(2.9 * len(arms), 3.4), sharey=True, squeeze=False)
    for ax, arm in zip(axes[0], arms):
        h, lo = data[f"{arm}_high"].mean(axis=1), data[f"{arm}_low"].mean(axis=1)
        ok = np.isfinite(h) & np.isfinite(lo)
        h, lo = h[ok], lo[ok]
        bp = ax.boxplot([h, lo], positions=[0, 1], widths=0.42, patch_artist=True, showfliers=False,
                        medianprops={"color": INK, "lw": 1.5}, whiskerprops={"color": AXIS},
                        capprops={"color": AXIS}, boxprops={"edgecolor": colours[arm], "lw": 1.2})
        for b in bp["boxes"]:
            b.set_facecolor(colours[arm] + "26")
        for i in range(len(h)):
            ax.plot([0.27, 0.73], [h[i], lo[i]], color=INK2, lw=0.6, alpha=0.5, zorder=2)
        ax.scatter(np.full(len(h), 0.27), h, s=16, color=colours[arm], edgecolor="white", linewidth=0.6, zorder=3)
        ax.scatter(np.full(len(lo), 0.73), lo, s=16, color=colours[arm], edgecolor="white", linewidth=0.6, zorder=3)
        c = res[arm][1]
        ax.text(0.5, 0.98, f"paired t = {c['t']:.2f}, p = {fmt_p(c['p'])}\nlow > high in {c['low_higher']} of {c['n']} pairs",
                transform=ax.transAxes, ha="center", va="top", fontsize=8, color=INK)
        ax.set_xticks([0, 1], ["high", "low"])
        ax.set_xlim(-0.45, 1.45)
        ax.set_xlabel("overall accuracy")
        ax.set_title(wrap(LABELS[arm], 34), fontsize=9, color=INK, loc="left")
        style(ax)
        ax.margins(y=0.25)
    axes[0, 0].set_ylabel("mean cortical E/I ratio")
    fig.suptitle("Lower cognition, higher E/I (14 pairs of high and low overall-accuracy groups)",
                 fontsize=10, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def agreement(path, arms, colours, res, corr) -> None:
    import matplotlib.pyplot as plt
    others = [a for a in arms if a != REFERENCE]
    fig, axes = plt.subplots(2, len(others), figsize=(3.3 * len(others), 6.4), squeeze=False)
    for row, (k, key, lab) in enumerate(((0, "slope", "regional age slope of E/I (per year)"),
                                         (1, "d", "regional Cohen's d, low - high"))):
        ref = res[REFERENCE][k][key]
        allv = np.concatenate([ref] + [res[a][k][key] for a in others])
        pad = 0.06 * np.ptp(allv)
        lim = [allv.min() - pad, allv.max() + pad]
        for ax, arm in zip(axes[row], others):
            y = res[arm][k][key]
            ax.plot(lim, lim, color=AXIS, lw=1, ls="--", zorder=1)
            ax.scatter(ref, y, s=18, color=colours[arm], edgecolor="white", linewidth=0.6, zorder=3)
            ax.text(0.04, 0.96, f"r = {corr(ref, y):.3f} (68 regions)", transform=ax.transAxes,
                    ha="left", va="top", fontsize=8, color=INK)
            ax.set_xlim(lim)
            ax.set_ylim(lim)
            ax.set_aspect("equal")
            ax.set_xlabel(f"{LABELS[REFERENCE]}", fontsize=8)
            ax.set_ylabel("ours", fontsize=8)
            ax.set_title(wrap(f"{lab}: {LABELS[arm]}", 40), fontsize=8.5, color=INK, loc="left")
            style(ax)
            ax.grid(axis="both", color=GRID, lw=0.6)
    fig.suptitle("Regional effects: ours vs the original Euler arm (dashed: identity)", fontsize=10,
                 color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def wrap(text: str, width: int = 38) -> str:
    import textwrap
    return "\n".join(textwrap.wrap(text, width))


# ---------------------------------------------------------------- main

def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--mesh", action="store_true", help="cache the fsaverage5 DK68 mesh (needs nibabel)")
    p.add_argument("--tag", default="")
    p.add_argument("--arms", nargs="+", default=["ours_sim", "ours_apick", REFERENCE])
    args = p.parse_args()
    if args.mesh:
        build_mesh()
        return
    if not MESH.is_file():
        raise SystemExit(f"{MESH} missing: run this script with --mesh in the delssome_fm env first")
    unknown = [a for a in args.arms if a not in LABELS]
    if unknown:
        raise SystemExit(f"unknown arms {unknown}; expected some of {list(LABELS)}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, Normalize
    sys.path.insert(0, str(REPO / "scripts"))
    from pnc_ei_report import age_stats, cog_stats, corr

    data = np.load(REPORT / f"report_data{args.tag}.npz")
    mesh = dict(np.load(MESH))
    arms = args.arms
    colours = {a: COLOURS[a] for a in arms}
    res = {a: (age_stats(data[f"{a}_age"], data["age"]), cog_stats(data[f"{a}_high"], data[f"{a}_low"]))
           for a in arms}
    missing = [a for a in arms if "slope" not in res[a][0] or "d" not in res[a][1]]
    if missing:
        raise SystemExit(f"too few complete groups for {missing}")
    seq = LinearSegmentedColormap.from_list("blue", RAMP)
    out = REPORT / "figures"
    out.mkdir(parents=True, exist_ok=True)

    age_scatter(out / f"pnc_age_scatter{args.tag}.png", arms, data, colours, res)
    cog_box(out / f"pnc_cog_box{args.tag}.png", arms, data, colours, res)
    if REFERENCE in arms and len(arms) > 1:
        agreement(out / f"pnc_agreement{args.tag}.png", arms, colours, res, corr)

    slopes = np.concatenate([res[a][0]["slope"] for a in arms])
    if slopes.max() < 0:          # every slope negative: darker = steeper decline
        cmap, norm, lab = seq.reversed(), Normalize(slopes.min(), slopes.max()), "age slope of E/I (per year); darker = steeper decline"
    else:
        raise SystemExit(f"positive age slopes (max {slopes.max():.4g}): the map needs a diverging scale")
    ref = res[REFERENCE][0]["slope"] if REFERENCE in arms else None
    rows = [(LABELS[a] + (f"   (map r vs Euler {corr(res[a][0]['slope'], ref):.3f})" if ref is not None and a != REFERENCE else ""),
             res[a][0]["slope"], res[a][0]["q"] < 0.05) for a in arms]
    brain_rows(out / f"pnc_age_maps{args.tag}.png", mesh, rows, cmap, norm, lab,
               "Regional age effect: slope of E/I on age, 29 groups (grey: FDR q >= 0.05, one-sided)")

    d = np.concatenate([res[a][1]["d"] for a in arms])
    if d.min() < 0:
        raise SystemExit(f"negative Cohen's d (min {d.min():.3g}): the map needs a diverging scale")
    ref = res[REFERENCE][1]["d"] if REFERENCE in arms else None
    rows = [(LABELS[a] + (f"   (map r vs Euler {corr(res[a][1]['d'], ref):.3f})" if ref is not None and a != REFERENCE else ""),
             res[a][1]["d"], res[a][1]["q"] < 0.05) for a in arms]
    brain_rows(out / f"pnc_cog_maps{args.tag}.png", mesh, rows, seq, Normalize(d.min(), d.max()),
               "Cohen's d of E/I, low - high overall accuracy; darker = larger",
               "Regional cognition effect: 14 pairs (grey: FDR q >= 0.05, paired t-test)")

    means = {a: np.nanmean(data[f"{a}_age"], axis=0) for a in arms}
    allm = np.concatenate(list(means.values()))
    ref = means.get(REFERENCE)
    rows = [(LABELS[a] + (f"   (map r vs Euler {corr(means[a], ref):.3f})" if ref is not None and a != REFERENCE else ""),
             means[a], np.ones(68, bool)) for a in arms]
    brain_rows(out / f"pnc_mean_ei_maps{args.tag}.png", mesh, rows, seq, Normalize(allm.min(), allm.max()),
               "E/I ratio, mean of the 29 age groups; darker = higher", "Regional E/I")
    print("\n".join(str(f) for f in sorted(out.glob(f"pnc_*{args.tag}.png"))))


if __name__ == "__main__":
    main()
