"""CMA-ES fits of the reference models under the original DELSSOME protocol, with the analytic
training cost (sim/protocol.py; architecture.md §7.19).

    run       CMA-ES runs first..stop-1 of one model with n surrogates per analytic FCD:
              <output_dir>/<model>_analytic<S>/seed<k>.npz
    retest    our test cost of the original arms' picks (export_original_cmaes.py):
              <output_dir>/retest/<model>_<arm>.npz
    accuracy  analytic vs recorded Euler cost of n children of the original Euler runs
              (the paper's Fig. 2): <output_dir>/accuracy/<model>.npz

    python scripts/fit_protocol.py run --model fic --surrogates 4 --first 0 --stop 1
    python scripts/fit_protocol.py retest --model fic --arm delssome --evaluations 2
    python scripts/fit_protocol.py accuracy --model fic --n 1000 --surrogates 4 --euler
"""

import argparse
import time
from pathlib import Path

import jax
import numpy as np

from delssome_fm.cluster.manifest import write_manifest
from delssome_fm.config import ProtocolConfig, SimConfig, load_config, override
from delssome_fm.sim import protocol as P


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("command", choices=("run", "retest", "accuracy"))
    p.add_argument("--config", type=Path, default=Path("configs/fit_protocol.yaml"))
    p.add_argument("--sim-config", type=Path, default=Path("configs/sim.yaml"))
    p.add_argument("--set", nargs="*", default=[], metavar="FIELD=VALUE")
    p.add_argument("--model", required=True)
    p.add_argument("--surrogates", type=int, help="run, accuracy: surrogate series per FCD")
    p.add_argument("--first", type=int)
    p.add_argument("--stop", type=int)
    p.add_argument("--arm", choices=("euler", "delssome"), help="retest")
    p.add_argument("--evaluations", type=int, default=2, help="retest: independent evaluations")
    p.add_argument("--n", type=int, help="accuracy: children")
    p.add_argument("--euler", action="store_true", help="accuracy: also our Euler cost")
    p.add_argument("--tag", default="", help="suffix of the output directory (e.g. a pilot)")
    args = p.parse_args()

    t0 = time.time()
    # full float32 matrix products everywhere: on a GPU, JAX's default may use TF32 (10-bit
    # mantissa) in the simulator's float32 coupling. No effect on CPU or on float64
    jax.config.update("jax_default_matmul_precision", "float32")
    print(f"JAX backend {jax.default_backend()}: {jax.devices()}", flush=True)
    cfg = override(load_config(args.config, ProtocolConfig), args.set)
    base = load_config(args.sim_config, SimConfig)
    model = cfg.models[P.model_index(cfg, args.model)]
    design = P.design_matrix(cfg)
    configs = [args.config, args.sim_config]
    extra = {"command": args.command, "model": args.model, "overrides": args.set}

    if args.command == "run":
        if args.surrogates is None or args.first is None or args.stop is None:
            p.error("run needs --surrogates, --first and --stop")
        inputs = {m: P.load_inputs(cfg, m) for m in P.MODES}
        ev = P.make_evaluators(cfg, model, base, args.surrogates)
        arm = f"analytic{args.surrogates}{args.tag}"
        for k in range(args.first, args.stop):
            t1 = time.time()
            print(f"{args.model} {arm} seed {k}", flush=True)
            out = P.fit(cfg, model, ev, design, inputs, k, log=lambda s: print(s, flush=True))
            path = P.output_path(cfg, args.model, arm, k)
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez(path, **{key: np.asarray(v) for key, v in out.items()})
            write_manifest(path.with_suffix(".manifest.json"), configs, cfg.seed,
                           time.time() - t1, {**extra, "arm": arm, "seed_index": k,
                                              "surrogates": args.surrogates,
                                              "backend": jax.default_backend(),
                                              "batch": P.BATCH[jax.default_backend()]})
            print(f"{path} [{time.time() - t1:.0f}s]", flush=True)
        return

    if args.command == "retest":
        if args.arm is None:
            p.error("retest needs --arm")
        exp = np.load(cfg.original_export_dir / f"{args.model}_{args.arm}.npz")
        ev = P.EulerCost(model, base, model.test_dt, model.test_burn_in_frames, cfg.n_dup,
                         cfg.batch_size)
        cost = P.retest(cfg, model, ev, design, P.load_inputs(cfg, "test"), exp["test_coefs"],
                        args.evaluations, stream=("euler", "delssome").index(args.arm))
        path = cfg.output_dir / "retest" / f"{args.model}_{args.arm}{args.tag}.npz"
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, cost=cost, recorded=exp["test_cost"], coefs=exp["test_coefs"])
        write_manifest(path.with_suffix(".manifest.json"), configs, cfg.seed, time.time() - t0,
                       {**extra, "arm": args.arm})
        print(f"{path}: mean total ours {np.nanmean(cost.sum(axis=2)):.3f}, recorded "
              f"{exp['test_cost'].sum(axis=1).mean():.3f} [{time.time() - t0:.0f}s]")
        return

    if args.n is None or args.surrogates is None:
        p.error("accuracy needs --n and --surrogates")
    exp = np.load(cfg.original_export_dir / f"{args.model}_euler.npz")
    dts = tuple(sorted({model.analytic_dt, model.train_dt}))
    euler = (P.EulerCost(model, base, model.train_dt, model.train_burn_in_frames, cfg.n_dup,
                         cfg.batch_size) if args.euler else None)
    out = P.accuracy(cfg, model, base, design, P.load_inputs(cfg, "train"), exp["train_coefs"],
                     exp["train_cost"], args.n, args.surrogates, dts, euler,
                     log=lambda s: print(s, flush=True))
    path = cfg.output_dir / "accuracy" / f"{args.model}{args.tag}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **out)
    write_manifest(path.with_suffix(".manifest.json"), configs, cfg.seed, time.time() - t0,
                   {**extra, "n": args.n, "surrogates": args.surrogates, "euler": args.euler})
    print(f"{path} [{time.time() - t0:.0f}s]")


if __name__ == "__main__":
    main()
