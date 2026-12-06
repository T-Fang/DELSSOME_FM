"""Submit scripts/fit_protocol_pnc.py jobs: one single-CPU job per PNC group (all its CMA-ES
runs, validation and E/I ratio). Dry run unless --submit. --only-missing skips groups whose
output exists. --code-dir runs the jobs from that checkout (a git worktree of the submitted
commit), so later edits to the repository cannot reach queued jobs.

    python scripts/submit_fit_protocol_pnc.py --cohorts age high low --walltime 03:00:00 \\
        --code-dir outputs/fit_protocol_pnc/code_<commit> --submit
"""

import argparse
from pathlib import Path

from delssome_fm.cluster.submit import Resources, submit_batch
from delssome_fm.config import ClusterConfig, ProtocolConfig, load_config, override

ENV = "JAX_PLATFORMS=cpu XLA_FLAGS=--xla_cpu_multi_thread_eigen=false OMP_NUM_THREADS=1"
COHORTS = {"age": 29, "high": 14, "low": 14}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", type=Path, default=Path("configs/fit_protocol_pnc.yaml"))
    p.add_argument("--sim-config", type=Path, default=Path("configs/sim_pnc.yaml"))
    p.add_argument("--set", nargs="*", default=[], metavar="FIELD=VALUE")
    p.add_argument("--cluster-config", type=Path, default=Path("configs/cluster.yaml"))
    p.add_argument("--cohorts", nargs="+", choices=sorted(COHORTS), required=True)
    p.add_argument("--groups", type=int, nargs="+", default=None, help="default: all")
    p.add_argument("--surrogates", type=int, default=4)
    p.add_argument("--tag", default="")
    p.add_argument("--walltime", required=True)
    p.add_argument("--mem", default="2G")
    p.add_argument("--only-missing", action="store_true")
    p.add_argument("--code-dir", type=Path, default=None)
    p.add_argument("--submit", action="store_true", help="actually submit (default: dry run)")
    args = p.parse_args()

    cfg = override(load_config(args.config, ProtocolConfig), args.set)
    prefix = ENV
    if args.code_dir is not None:
        code = args.code_dir.resolve()
        if not (code / "src" / "delssome_fm").is_dir() or not (code / ".git").exists():
            p.error(f"{code} is not a checkout of this repository (src/delssome_fm, .git)")
        for f in (args.config, args.sim_config):
            if (code / f).read_text() != f.read_text():
                p.error(f"{code / f} differs from {f}")
        prefix = f"cd {code} && {ENV} PYTHONPATH={code / 'src'}"
    sets = f" --set {' '.join(args.set)}" if args.set else ""
    tag = f" --tag {args.tag}" if args.tag else ""
    resources = Resources(walltime=args.walltime, memory=args.mem, ncpus=1, ngpus=0)
    requests = []
    for c in args.cohorts:
        groups = range(1, COHORTS[c] + 1) if args.groups is None else args.groups
        for g in groups:
            if not 1 <= g <= COHORTS[c]:
                p.error(f"group {g} outside 1..{COHORTS[c]} for {c}")
            out = cfg.output_dir / f"{c}{args.tag}" / f"group{g:02d}.npz"
            if args.only_missing and out.is_file():
                continue
            requests.append((f"{prefix} python scripts/fit_protocol_pnc.py --config {args.config} "
                             f"--sim-config {args.sim_config}{sets} --cohort {c} --group {g} "
                             f"--surrogates {args.surrogates}{tag}", f"pnc_{c}_{g}{args.tag}",
                             resources))
    submit_batch(requests, load_config(args.cluster_config, ClusterConfig),
                 dry_run=not args.submit)
    print(f"{'submitted' if args.submit else 'dry run:'} {len(requests)} jobs")


if __name__ == "__main__":
    main()
