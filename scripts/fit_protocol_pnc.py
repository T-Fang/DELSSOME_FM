"""FIC fits of one PNC group under the original pFIC protocol, with the analytic training cost
(sim/protocol.py, PNC paragraph; configs/fit_protocol_pnc.yaml with configs/sim_pnc.yaml).

n_seeds CMA-ES runs on the group's training data, each generation's best child validated by
Euler on its validation data, the best validated child of all runs -> its E/I ratio (Euler at
test_dt on SC_EI, protocol.EIRatio) and the fixed-point E/I of the linearised network.
Output <output_dir>/<cohort>/group<NN>.npz.

    cohort age: input/PNC/age_group/<g> (g = 1..29); high / low:
    input/PNC/overall_acc_group/<cohort>/<g> (g = 1..14)
    run r of a group uses seed index (cohort_id * 100 + g) * 10 + r (cohort_id age 1, high 2,
    low 3); its E/I simulations the key [seed, model, 9000000 + cohort_id * 100 + g]

    python scripts/fit_protocol_pnc.py --cohort age --group 1
"""

import argparse
import time
from pathlib import Path

import jax
import numpy as np

from delssome_fm.cluster.manifest import write_manifest
from delssome_fm.config import ProtocolConfig, SimConfig, load_config, override
from delssome_fm.data.empirical import N_REGIONS, read_csv_array
from delssome_fm.sim import protocol as P
from delssome_fm.sim.integrate import rescale_sc

COHORTS = {"age": (1, 29), "high": (2, 14), "low": (3, 14)}   # cohort -> (id, groups)


def group_dir(root: Path, cohort: str, group: int) -> Path:
    return root / "age_group" / str(group) if cohort == "age" else \
        root / "overall_acc_group" / cohort / str(group)


def mean_of(path: Path) -> float:
    v = np.loadtxt(path, ndmin=1)
    if v.size == 0 or not np.isfinite(v).all():
        raise ValueError(f"{path}: expected finite numbers, found {v}")
    return float(v.mean())


def stack(runs: list[dict], key: str) -> np.ndarray:
    """One field over runs; a failed run (no validation) gets NaN of the shape of the others."""
    have = [r[key] for r in runs if key in r]
    if not have:
        raise KeyError(f"no run has {key!r}")
    shape, dtype = np.shape(have[0]), np.asarray(have[0]).dtype
    fill = np.nan if np.issubdtype(dtype, np.floating) else -1
    return np.stack([np.asarray(r[key]) if key in r else np.full(shape, fill, dtype) for r in runs])


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", type=Path, default=Path("configs/fit_protocol_pnc.yaml"))
    p.add_argument("--sim-config", type=Path, default=Path("configs/sim_pnc.yaml"))
    p.add_argument("--set", nargs="*", default=[], metavar="FIELD=VALUE")
    p.add_argument("--cohort", choices=sorted(COHORTS), required=True)
    p.add_argument("--group", type=int, required=True)
    p.add_argument("--surrogates", type=int, default=4)
    p.add_argument("--tag", default="", help="suffix of the cohort's output directory")
    args = p.parse_args()

    t0 = time.time()
    jax.config.update("jax_default_matmul_precision", "float32")
    cohort_id, n_groups = COHORTS[args.cohort]
    if not 1 <= args.group <= n_groups:
        p.error(f"--group for {args.cohort} must be in 1..{n_groups}, found {args.group}")
    cfg = override(load_config(args.config, ProtocolConfig), args.set)
    base = load_config(args.sim_config, SimConfig)
    if len(cfg.models) != 1 or cfg.models[0].name != "fic":
        raise ValueError(f"{args.config}: expected the one model fic, found "
                         f"{[m.name for m in cfg.models]}")
    d = group_dir(cfg.original_input_dir, args.cohort, args.group)
    inputs = {m: P.load_inputs(cfg, m, d) for m in ("train", "validation")}
    model = P.fc_range(cfg.models[0], inputs["train"].fc)
    design = P.design_matrix(cfg, d)
    ev = P.make_evaluators(cfg, model, base, args.surrogates)
    key_g = cohort_id * 100 + args.group
    print(f"JAX backend {jax.default_backend()}; {args.cohort} group {args.group} ({d}); w_EI "
          f"range {model.ranges[1]}", flush=True)

    runs = []
    for r in range(cfg.n_seeds):
        t1 = time.time()
        print(f"run {r}", flush=True)
        runs.append(P.fit(cfg, model, ev, design, inputs, key_g * 10 + r,
                          log=lambda s: print(s, flush=True), test=False))
        print(f"run {r} done [{time.time() - t1:.0f}s]", flush=True)

    val = stack(runs, "val_euler").sum(axis=2)                    # (R, E); NaN: invalid/failed
    if not np.isfinite(val).any():
        raise ValueError("no finite validation cost in any run")
    r_best, e_best = np.unravel_index(np.nanargmin(val), val.shape)
    coefs = runs[r_best]["val_coefs"][e_best]
    vector = P.expand(coefs, design)[0]
    print(f"best validated child: run {r_best} generation {e_best}, validation total "
          f"{val[r_best, e_best]:.3f}", flush=True)

    t2 = time.time()
    sc_ei = np.asarray(rescale_sc(read_csv_array(d / "SC_EI.csv", (N_REGIONS, N_REGIONS))))
    ei = P.EIRatio(model, base, cfg.n_dup)(vector, sc_ei, P._key([cfg.seed, 0, 9_000_000 + key_g]))
    a_status, a_ei = P.analytic_ei(ev.analytic, vector, sc_ei)
    ei_s = time.time() - t2
    print(f"E/I: mean {np.mean(ei['ei']):.4f} ({int(ei['n_valid'])} of {cfg.n_dup} simulations); "
          f"fixed point {a_status} {np.mean(a_ei):.4f} [{ei_s:.0f}s]", flush=True)

    fields = ["coefs", "cost", "status", "source", "analytic_s", "simulate_s", "n_simulated",
              "n_redrawn", "redrawn_status", "attempt", "failed_at", "m", "sigma", "cov",
              "train_s", "val_coefs", "val_euler", "val_analytic", "val_analytic_source",
              "val_euler_s", "val_analytic_s"]
    out = {f: stack(runs, f) for f in fields}
    out.update({"pick_run": r_best, "pick_epoch": e_best, "pick_coefs": coefs,
                "pick_vector": vector, "pick_val_euler": runs[r_best]["val_euler"][e_best],
                "wei_range": np.array(model.ranges[1]),
                "ei": ei["ei"], "s_e": ei["s_e"], "s_i": ei["s_i"], "ei_each": ei["ei_each"],
                "ei_n_valid": ei["n_valid"], "ei_s": ei_s,
                "analytic_ei": a_ei, "analytic_ei_status": a_status,
                "age_train": mean_of(d / "training_subject_age.txt"),
                "age_validation": mean_of(d / "validation_subject_age.txt"),
                "cohort": args.cohort, "group": args.group, "surrogates": args.surrogates})
    path = cfg.output_dir / f"{args.cohort}{args.tag}" / f"group{args.group:02d}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **{k: np.asarray(v) for k, v in out.items()})
    write_manifest(path.with_suffix(".manifest.json"), [args.config, args.sim_config], cfg.seed,
                   time.time() - t0, {"cohort": args.cohort, "group": args.group,
                                      "surrogates": args.surrogates, "overrides": args.set,
                                      "backend": jax.default_backend(),
                                      "batch": P.BATCH[jax.default_backend()]})
    print(f"{path} [{time.time() - t0:.0f}s]", flush=True)


if __name__ == "__main__":
    main()
