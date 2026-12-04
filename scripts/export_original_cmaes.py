"""Export the original DELSSOME's CMA-ES runs (torch .pth) to .npz: the Euler and DELSSOME
arms behind Figs 3 and 5 of the paper (sim/protocol.py, architecture.md §7.19).

Needs torch, so run it in delssome_fm_train. Imports nothing from delssome_fm.

    python scripts/export_original_cmaes.py \\
        --params-root /mnt/nas/CSC21/Yeolab/Users/tzeng/Python/DELSSOME_plus/params \\
        --out-dir outputs/fit_protocol/original --n-seeds 50

Arms (params/<model>_HCPYA/notes.txt; the trials whose t-test p values the paper quotes):
Euler = trial1 of each model; DELSSOME = pFIC trial3 (p 0.38), pMFM trial4 (p 0.12), Hopf
trial2 (p 0.28). Writes <out-dir>/<model>_<arm>.npz, one row per seed (S = n_seeds):

    torch_seed (S,)               the seed of the CMA-ES training run (final_state 'seed')
    init_uniform (S, 3N+1)        torch.rand(3N+1) under that seed: the draw _init_CMA_ES
                                  scales into the search range (the run's m_0 and C_0)
    m, sigma, cov, p_sigma, p_c   the final CMA-ES state (S, 10), (S,), (S, 10, 10), (S, 10), (S, 10)
    train_coefs (S, E, L, 10)     every sampled child as its 10 coefficients (recovered from the
                                  saved 3N+1 vector by least squares; residual checked)
    train_cost (S, E, L, 3)       its recorded 1 - r, d, KS (Euler cost or DELSSOME's
                                  prediction); NaN where the child was invalid
    val_coefs (S, E, 10), val_cost (S, E, 3)   each epoch's best child and its validation cost
    test_coefs (S, 10), test_cost (S, 3), test_seed (S,)
"""

import argparse
from pathlib import Path

import numpy as np
import torch

ARMS = {"euler": {"fic": "pFIC_HCPYA/trial1", "mfm": "pMFM_HCPYA/trial1", "hopf": "Hopf_HCPYA/trial1"},
        "delssome": {"fic": "pFIC_HCPYA/trial3", "mfm": "pMFM_HCPYA/trial4",
                     "hopf": "Hopf_HCPYA/trial2"}}
FINAL_STATE = {"fic": "final_state_pFIC.pth", "mfm": "final_state.pth", "hopf": "final_state.pth"}
N, EPOCHS, CHILDREN, RESIDUAL = 68, 100, 100, 1e-9


def load(path: Path) -> dict:
    return torch.load(path, map_location="cpu", weights_only=False)


def to_coefs(vectors: np.ndarray, pinv: np.ndarray, design: np.ndarray) -> np.ndarray:
    """(3N+1, K) original vectors -> (K, 10) coefficients [p1 (3), p2 (3), G, sigma (3)]."""
    out = np.empty((vectors.shape[1], 10))
    for rows, cols in ((slice(0, N), slice(0, 3)), (slice(N, 2 * N), slice(3, 6)),
                       (slice(2 * N + 1, 3 * N + 1), slice(7, 10))):
        c = pinv @ vectors[rows]
        err = np.abs(design @ c - vectors[rows]).max() / max(np.abs(vectors[rows]).max(), 1e-12)
        if err > RESIDUAL:
            raise ValueError(f"a saved vector is not in the parameterisation: relative residual {err:.1e}")
        out[:, cols] = c.T
    out[:, 6] = vectors[2 * N]
    return out


def export(root: Path, sub: str, model: str, n_seeds: int, design: np.ndarray) -> dict:
    pinv = np.linalg.pinv(design)
    rows = []
    for s in range(1, n_seeds + 1):
        run = root / sub
        final = load(run / "train" / f"seed{s}" / FINAL_STATE[model])
        if int(final["epoch"]) != EPOCHS - 1:
            raise ValueError(f"{run} seed{s}: final epoch {final['epoch']}, expected {EPOCHS - 1}")
        torch.manual_seed(int(final["seed"]))
        u = torch.rand(3 * N + 1, dtype=torch.float64).numpy()
        coefs = np.empty((EPOCHS, CHILDREN, 10))
        cost = np.full((EPOCHS, CHILDREN, 3), np.nan)
        for e in range(EPOCHS):
            d = load(run / "train" / f"seed{s}" / f"param_save_epoch{e}.pth")
            p = d["parameter"].double().numpy()
            if p.shape != (3 * N + 1, CHILDREN):
                raise ValueError(f"{run} seed{s} epoch {e}: parameter {p.shape}")
            coefs[e] = to_coefs(p, pinv, design)
            valid = d["valid_param_list"].long().numpy()
            cost[e, valid] = d["FC_FCD_loss"].double().numpy()[: len(valid)]
        v = load(run / "validation" / f"seed{s}" / "best_params_all_epochs.pth")
        val_cost = np.full((EPOCHS, 3), np.nan)
        vl = v["valid_param_list"].long().numpy()
        val_cost[vl] = np.stack([v[k].double().numpy() for k in ("corr_loss", "l1_loss", "ks_loss")], 1)
        t = load(run / "test" / f"seed{s}" / "test_results.pth")
        rows.append(dict(
            torch_seed=int(final["seed"]), init_uniform=u,
            m=final["m"].double().numpy().reshape(10), sigma=float(final["sigma"]),
            cov=final["cov"].double().numpy(), p_sigma=final["p_sigma"].double().numpy().reshape(10),
            p_c=final["p_c"].double().numpy().reshape(10), train_coefs=coefs, train_cost=cost,
            val_coefs=to_coefs(v["parameter"].double().numpy(), pinv, design), val_cost=val_cost,
            test_coefs=to_coefs(t["parameter"].double().numpy().reshape(-1, 1), pinv, design)[0],
            test_cost=np.array([float(t[k][0]) for k in ("corr_loss", "l1_loss", "ks_loss")]),
            test_seed=int(t["seed"])))
        print(f"  {model} {sub} seed{s}", flush=True)
    return {k: np.stack([np.asarray(r[k]) for r in rows]) for k in rows[0]}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--params-root", type=Path, required=True)
    p.add_argument("--input-dir", type=Path, required=True,
                   help="the original inputs (myelin.csv, rsfc_gradient.csv)")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--n-seeds", type=int, required=True)
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    myelin = np.loadtxt(args.input_dir / "myelin.csv", delimiter=",")
    grad = np.loadtxt(args.input_dir / "rsfc_gradient.csv", delimiter=",")
    design = np.stack([np.ones(N), myelin, grad], axis=1)
    for arm, subs in ARMS.items():
        for model, sub in subs.items():
            out = export(args.params_root, sub, model, args.n_seeds, design)
            np.savez(args.out_dir / f"{model}_{arm}.npz", source=str(args.params_root / sub), **out)
            total = out["test_cost"].sum(axis=1)
            print(f"{model} {arm}: mean recorded test total {total.mean():.3f}", flush=True)


if __name__ == "__main__":
    main()
