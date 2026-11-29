"""Per-row metrics (train/evaluate.row_metrics) of stage-1 models on every in-use row of val
and test, saved so that they can be summarised on any subset of rows afterwards (e.g. the rows
the analytic-only baseline covers, scripts/analytic_baseline_report.py). Writes
<out-root>/<run>/row_metrics_<split>.npz (run = the checkpoint's directory name) with `rows`
and every row_metrics array. A GPU job (~3 min per split and run):

    python scripts/row_metrics_dump.py --checkpoints outputs/stage1/anch_anfcd_heads/step175000.ckpt
"""

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from delssome_fm.train.data import TrainingStore
from delssome_fm.train.evaluate import load_stage1, row_metrics, summarise_rows


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--checkpoints", type=Path, nargs="+", required=True)
    p.add_argument("--splits", nargs="+", default=["val", "test"])
    p.add_argument("--out-root", type=Path, default=Path("outputs/report_sinh"))
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    for ckpt in args.checkpoints:
        module = load_stage1(ckpt).to(device)
        out = args.out_root / ckpt.parent.name
        out.mkdir(parents=True, exist_ok=True)
        for split in args.splits:
            t0 = time.time()
            store = TrainingStore(module.cfg.store_dir, split, **module.store_options)
            rows = store.in_use
            r = row_metrics(module, store, rows, num_workers=args.workers)
            np.savez(out / f"row_metrics_{split}.npz", checkpoint=str(ckpt), rows=rows, **r)
            s = summarise_rows(r)
            print(f"{ckpt.parent.name} {split}: {len(rows)} rows in {time.time() - t0:.0f} s, "
                  f"total {s['total']:.3f}, coupled 1-r {s.get('cost_corr_coupled', np.nan):.3f}",
                  flush=True)


if __name__ == "__main__":
    main()
