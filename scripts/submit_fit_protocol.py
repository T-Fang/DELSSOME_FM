"""Submit scripts/fit_protocol.py jobs (sim/protocol.py): single-CPU jobs of --per-job CMA-ES
runs each (run), one per model and original arm (retest), or per model (accuracy). Dry run
unless --submit. --only-missing skips runs whose output exists. --code-dir runs the jobs from
that checkout (a git worktree of the submitted commit), so later edits to the repository cannot
reach queued jobs. --gpu: one GPU per job (type: a free H200, else a free H100, else the L40S
queue), JAX on the GPU (the analytic batch and the simulator); without it JAX is held to the
CPU. --tag: suffix of the run's output directory (<model>_analytic<S><tag>).

    python scripts/submit_fit_protocol.py run --models mfm fic hopf --surrogates 1 4 \\
        --first 0 --stop 50 --walltime 06:00:00 --code-dir outputs/fit_protocol/code_<commit>
    python scripts/submit_fit_protocol.py run --models fic --surrogates 4 --first 0 --stop 50 \\
        --per-job 10 --gpu --mem 32G --walltime 04:00:00
    python scripts/submit_fit_protocol.py retest --models mfm fic hopf --walltime 04:00:00
    python scripts/submit_fit_protocol.py accuracy --models mfm fic hopf --n 1000 \\
        --walltime 18:00:00
"""

import argparse
import dataclasses
from pathlib import Path

from delssome_fm.cluster.submit import Resources, free_gpu_type, submit_batch
from delssome_fm.config import ClusterConfig, ProtocolConfig, load_config, override
from delssome_fm.sim import protocol as P

ENV = "JAX_PLATFORMS=cpu XLA_FLAGS=--xla_cpu_multi_thread_eigen=false OMP_NUM_THREADS=1"
# cuda first (the default backend), cpu for the per-child analytic path (protocol.AnalyticCost)
ENV_GPU = "JAX_PLATFORMS=cuda,cpu OMP_NUM_THREADS=1"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("command", choices=("run", "retest", "accuracy"))
    p.add_argument("--config", type=Path, default=Path("configs/fit_protocol.yaml"))
    p.add_argument("--set", nargs="*", default=[], metavar="FIELD=VALUE")
    p.add_argument("--cluster-config", type=Path, default=Path("configs/cluster.yaml"))
    p.add_argument("--models", nargs="+", required=True)
    p.add_argument("--surrogates", type=int, nargs="+", default=[4])
    p.add_argument("--first", type=int, default=0)
    p.add_argument("--stop", type=int, default=None, help="default: n_seeds")
    p.add_argument("--n", type=int, default=1000, help="accuracy: children")
    p.add_argument("--walltime", required=True)
    p.add_argument("--mem", default="4G")
    p.add_argument("--per-job", type=int, default=1, help="run: consecutive seeds per job")
    p.add_argument("--tag", default="", help="run: suffix of the output directory")
    p.add_argument("--gpu", action="store_true", help="one GPU per job (JAX on the GPU)")
    p.add_argument("--only-missing", action="store_true")
    p.add_argument("--code-dir", type=Path, default=None)
    p.add_argument("--submit", action="store_true", help="actually submit (default: dry run)")
    args = p.parse_args()

    cfg = override(load_config(args.config, ProtocolConfig), args.set)
    for m in args.models:
        P.model_index(cfg, m)
    if args.per_job < 1:
        p.error(f"--per-job must be >= 1, found {args.per_job}")
    if args.command != "run" and (args.per_job != 1 or args.tag):
        p.error("--per-job and --tag apply to run only")
    sets = f" --set {' '.join(args.set)}" if args.set else ""
    env = ENV_GPU if args.gpu else ENV
    prefix = env
    if args.code_dir is not None:
        code = args.code_dir.resolve()
        if not (code / "src" / "delssome_fm").is_dir() or not (code / ".git").exists():
            p.error(f"{code} is not a checkout of this repository (src/delssome_fm, .git)")
        if (code / args.config).read_text() != args.config.read_text():
            p.error(f"{code / args.config} differs from {args.config}")
        prefix = f"cd {code} && {env} PYTHONPATH={code / 'src'}"
    base = f"{prefix} python scripts/fit_protocol.py"
    resources = Resources(walltime=args.walltime, memory=args.mem, ncpus=1,
                          ngpus=1 if args.gpu else 0)
    if args.gpu:
        gpu_type, free = free_gpu_type(resources, load_config(args.cluster_config, ClusterConfig))
        print(f"[gpu] free GPUs {free}; chosen {gpu_type}")
        resources = dataclasses.replace(resources, gpu_type=gpu_type)
    tag = f" --tag {args.tag}" if args.tag else ""
    requests = []
    if args.command == "run":
        stop = cfg.n_seeds if args.stop is None else args.stop
        for s in args.surrogates:
            for m in args.models:
                todo = [k for k in range(args.first, stop) if not (
                    args.only_missing
                    and P.output_path(cfg, m, f"analytic{s}{args.tag}", k).is_file())]
                # consecutive seeds only: a job runs --first .. --stop
                runs: list[list[int]] = []
                for k in todo:
                    if runs and k == runs[-1][-1] + 1 and len(runs[-1]) < args.per_job:
                        runs[-1].append(k)
                    else:
                        runs.append([k])
                for r in runs:
                    requests.append((f"{base} run --config {args.config}{sets} --model {m} "
                                     f"--surrogates {s} --first {r[0]} --stop {r[-1] + 1}{tag}",
                                     f"fp_{m}_a{s}{args.tag}_{r[0]}", resources))
    elif args.command == "retest":
        for m in args.models:
            for arm in ("euler", "delssome"):
                requests.append((f"{base} retest --config {args.config}{sets} --model {m} "
                                 f"--arm {arm} --evaluations 2", f"fp_retest_{m}_{arm}", resources))
    else:
        for m in args.models:
            requests.append((f"{base} accuracy --config {args.config}{sets} --model {m} "
                             f"--n {args.n} --surrogates 4 --euler", f"fp_acc_{m}", resources))
    submit_batch(requests, load_config(args.cluster_config, ClusterConfig),
                 dry_run=not args.submit)
    print(f"{'submitted' if args.submit else 'dry run:'} {len(requests)} jobs")


if __name__ == "__main__":
    main()
