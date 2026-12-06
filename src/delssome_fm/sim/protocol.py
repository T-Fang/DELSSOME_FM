"""The original DELSSOME's CMA-ES fitting protocol (Zeng et al. 2026 §2.3, SI S2), with a
swappable training-phase cost: the paper swaps Euler simulation for the DELSSOME predictor
(Figs 3, 5); here the linearised network (sim/linear.py, architecture.md §7.13-7.14) takes
its place (architecture.md §7.19).

A port of the original's own CMA-ES (tzeng DELSSOME_plus/scripts/CBIG_{pFIC,pMFM,Hopf}_
optimizer.py: CMAES_Trainer), not pycma:

    search space  10 coefficients: p1 = c0 + c1 myelin + c2 gradient, p2 likewise (c3..c5),
                  G (c6), sigma likewise (c7..c9); a child is valid if every one of its 3N+1
                  parameters lies in the model's ranges (and, for FIC, its w_EI correlates
                  with myelin <= 0 and with the gradient >= 0); invalid draws are redrawn
    start         a uniform draw in the ranges, projected onto the coefficients (m_0);
                  C_0 = diag(m_0[0], m_0[0], m_0[0], m_0[3] x3, 0.4, 0.0005 x3)^2; sigma_0 0.2
    generation    100 children; the 10 with the lowest total cost (finite costs only; fewer
                  if fewer are finite, none -> the generation fails) update the distribution
                  with weights proportional to 1 / cost (not the usual log-rank weights)
    failure       in the first generation: restart from a new draw (up to max_attempts);
                  later: the run ends without a result (the Euler arm's rule)

`update` replays the original exactly: fed a recorded run's children and costs it reproduces
the run's saved final state (tests/test_protocol.py). Sampling uses numpy, so a run does not
repeat the original's random numbers; the paper's arms used independent seeds too.

Then validation and test as the original: the best child of each generation (100 candidates)
is simulated on the validation group (Euler at train_dt, n_dup simulations: FC averaged, FCD
histograms summed, one cost); the best of those on the test group (Euler at test_dt). Each
group has its own SC, FC and FCD CDF (input/HCPYA/DK68/*_<mode>; the SI says the training
SC was used throughout, the code reads each mode's).

The analytic cost of a child: the linearised network at analytic_dt from the original's
initial state; 1 - r and d from its analytic FC, KS from the summed FCD histograms of
n_surrogates surrogate series (10,000 bins, as the original). A child without an analytic
answer (status other than stable, or an FCD whose count is short: a window without variance)
is simulated as the Euler arm would (train_dt, n_dup simulations): the working policy of
2026-11-17. FIC children whose w_IE solve fails are invalid, as the original's NaN rate.
A generation's analytic costs are computed in one batch (sim/linear_batch.py: CPU or GPU,
architecture.md §7.20); a child the batch defers goes through sim/linear.py alone.
A training child with no analytic answer at all is simulated (config no_answer: simulate)
or replaced by new children of the same distribution until every child of the generation
has one (no_answer: redraw; redraw_unanswered).

PNC (the original's pFIC replication: CBIG_CMAES_main_pFIC.py --mode train_val_EI with
config/PNC_CMAES_main_pFIC.ini; scripts/fit_protocol_pnc.py): per group, 5 runs of 50
generations, each generation's best child validated (no test group), the best of all
validated children -> `ei_ratio`. FIC's w_EI range depends on the group's training FC
(`fc_range`) and children whose w_EI SD is below p2_min_std are redrawn.
"""

from __future__ import annotations

import dataclasses
import time
from dataclasses import dataclass
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import scipy.io

from delssome_fm.config import ProtocolConfig, ProtocolModel, SimConfig
from delssome_fm.data.empirical import FCD_BINS, N_REGIONS, read_csv_array
from delssome_fm.sim import fic
from delssome_fm.sim.cost import delssome_cost
from delssome_fm.sim.integrate import make_batch_simulate, rescale_sc
from delssome_fm.sim.linear import LinearModel, analytic_fc, surrogate
from delssome_fm.sim.linear_batch import BatchLinear
from delssome_fm.sim.reproduce import TestInputs, card_inputs
from delssome_fm.sim.summary import fcd_cdf, functional_connectivity
from delssome_fm.spec.compile import compile_card
from delssome_fm.spec.reference import load_reference

MODES = ("train", "validation", "test")
N_COEF = 10
SOURCES = ("analytic", "simulated", "invalid")      # how a child's cost was obtained
STATUSES = ("stable", "unstable", "none", "integrator", "fcd_short", "fic_unsolved")
STAGE = {"train": 0, "validation": 1, "test": 2}
# the analytic batch per JAX backend: (draws per jitted call, surrogate series per FCD step).
# Memory and speed only (results equal to rounding): on CPU a chunk's doubling runs as long as
# its slowest draw, so small chunks; a GPU takes a whole generation
BATCH = {"cpu": (4, 1), "gpu": (100, 32)}


# ---------------------------------------------------------------- inputs and parameterisation

def load_inputs(cfg: ProtocolConfig, mode: str, input_dir: Path | None = None) -> TestInputs:
    """The original's group inputs of one mode: SC rescaled to max 0.02, FC, FCD CDF; from
    input_dir (a PNC group) or cfg.original_input_dir."""
    if mode not in MODES:
        raise ValueError(f"mode {mode!r}: expected one of {MODES}")
    d = cfg.original_input_dir if input_dir is None else input_dir
    fcd = scipy.io.loadmat(d / f"FCD_CDF_{mode}.mat")["FCD_CDF"].reshape(-1)
    if fcd.shape != (FCD_BINS,):
        raise ValueError(f"FCD_CDF_{mode}.mat: expected ({FCD_BINS},), found {fcd.shape}")
    sc = read_csv_array(d / f"SC_{mode}.csv", (N_REGIONS, N_REGIONS))
    return TestInputs(sc=np.asarray(rescale_sc(jnp.asarray(sc))),
                      fc=read_csv_array(d / f"FC_{mode}.csv", (N_REGIONS, N_REGIONS)), fcd_cdf=fcd)


def design_matrix(cfg: ProtocolConfig, input_dir: Path | None = None) -> np.ndarray:
    """(N, 3) columns 1, myelin, FC gradient (the original's concat_mat)."""
    d = cfg.original_input_dir if input_dir is None else input_dir
    cols = [np.loadtxt(d / f, delimiter=",") for f in ("myelin.csv", "rsfc_gradient.csv")]
    for c in cols:
        if c.shape != (N_REGIONS,):
            raise ValueError(f"a covariate has shape {c.shape}, expected ({N_REGIONS},)")
    return np.stack([np.ones(N_REGIONS), *cols], axis=1)


def expand(coefs: np.ndarray, design: np.ndarray) -> np.ndarray:
    """(K, 10) coefficients -> (K, 3N+1) original vectors [p1 (N), p2 (N), G, sigma (N)]."""
    c = np.atleast_2d(coefs)
    return np.concatenate([c[:, 0:3] @ design.T, c[:, 3:6] @ design.T, c[:, 6:7],
                           c[:, 7:10] @ design.T], axis=1)


def _bounds(model: ProtocolModel, n: int) -> tuple[np.ndarray, np.ndarray]:
    """(3N+1,) low and high of every parameter."""
    if len(model.ranges) != 4:
        raise ValueError(f"{model.name}: expected 4 ranges (p1, p2, G, sigma), found {len(model.ranges)}")
    r = np.concatenate([np.tile(np.asarray(model.ranges[i], float), (count, 1))
                        for i, count in enumerate((n, n, 1, n))])
    if not (r[:, 0] <= r[:, 1]).all():
        raise ValueError(f"{model.name}: a range has low > high: {model.ranges}")
    return r[:, 0], r[:, 1]


def _corr(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """(K, N), (N,) -> (K,) Pearson correlation of each row with y (NaN for a constant row,
    as the original's CBIG_corr; NaN fails no constraint)."""
    xc = x - x.mean(axis=1, keepdims=True)
    yc = y - y.mean()
    with np.errstate(invalid="ignore", divide="ignore"):
        return (xc @ yc) / (np.linalg.norm(xc, axis=1) * np.linalg.norm(yc))


def valid_children(vectors: np.ndarray, model: ProtocolModel, design: np.ndarray) -> np.ndarray:
    """(K, 3N+1) -> (K,) bool: inside the ranges (and FIC's w_EI correlation signs, and its
    SD (ddof 1, as torch.std) >= p2_min_std when that is > 0)."""
    n = design.shape[0]
    low, high = _bounds(model, n)
    ok = ((vectors >= low) & (vectors <= high)).all(axis=1)
    p2 = vectors[:, n:2 * n]
    if model.p2_correlation:
        ok &= ~(_corr(p2, design[:, 1]) > 0) & ~(_corr(p2, design[:, 2]) < 0)
    if model.p2_min_std < 0:
        raise ValueError(f"{model.name}: p2_min_std must be >= 0, found {model.p2_min_std}")
    if model.p2_min_std > 0:
        ok &= ~(p2.std(axis=1, ddof=1) < model.p2_min_std)
    return ok


def fc_range(model: ProtocolModel, fc: np.ndarray) -> ProtocolModel:
    """The model with p2's range set from the training FC (N, N) by p2_fc_range (a, b, c, d):
    [clip(c F + d, 0, 3.5), clip(a F + b, 3.2, 5)], F = mean of the whole matrix (diagonal
    included), as the original's get_wei_range; the model unchanged if p2_fc_range is ()."""
    if not model.p2_fc_range:
        return model
    if len(model.p2_fc_range) != 4:
        raise ValueError(f"{model.name}: p2_fc_range needs (a, b, c, d), found {model.p2_fc_range}")
    a, b, c, d = model.p2_fc_range
    f = float(np.mean(fc))
    low, high = min(max(c * f + d, 0.0), 3.5), min(max(a * f + b, 3.2), 5.0)
    ranges = (model.ranges[0], (low, high), *model.ranges[2:])
    return dataclasses.replace(model, ranges=ranges)


# ---------------------------------------------------------------- the original's CMA-ES

@dataclass(frozen=True)
class CmaState:
    m: np.ndarray        # (10,)
    sigma: float
    cov: np.ndarray      # (10, 10)
    p_sigma: np.ndarray  # (10,)
    p_c: np.ndarray      # (10,)


def initial_state(u: np.ndarray, model: ProtocolModel, design: np.ndarray, sigma0: float
                  ) -> CmaState:
    """u: (3N+1,) uniform draws on [0, 1) -> the original's m_0, C_0 (_init_CMA_ES)."""
    n = design.shape[0]
    low, high = _bounds(model, n)
    if u.shape != low.shape:
        raise ValueError(f"u: expected {low.shape}, found {u.shape}")
    x = u * (high - low) + low
    pinv = np.linalg.pinv(design)
    p1, p2, s = pinv @ x[0:n], pinv @ x[n:2 * n], pinv @ x[2 * n + 1:]
    m = np.concatenate([p1, p2, [x[2 * n]], s])
    lam = np.concatenate([np.full(3, p1[0]), np.full(3, p2[0]), [0.4], np.full(3, 0.0005)])
    return CmaState(m=m, sigma=float(sigma0), cov=np.diag(lam ** 2), p_sigma=np.zeros(N_COEF),
                    p_c=np.zeros(N_COEF))


def update(s: CmaState, selected: np.ndarray, losses: np.ndarray, k: int) -> CmaState:
    """The original's _update_CMA_ES: selected (mu, 10) children in ascending cost order,
    losses (mu,) their total costs (> 0), k the generation (from 0)."""
    n = N_COEF
    if not (np.isfinite(losses).all() and (losses > 0).all()):
        raise ValueError(f"update needs finite positive costs, found {losses}")
    w = (1.0 / losses) / np.sum(1.0 / losses)
    m = selected.T @ w
    mueff = 1.0 / np.sum(w ** 2)
    lam, V = np.linalg.eigh(s.cov)
    inv_sqrt = V @ np.diag(np.sqrt(lam) ** -1) @ V.T
    c_sigma = (mueff + 2) / (n + mueff + 5)
    c_c = (4 + mueff / n) / (n + 4 + 2 * mueff / n)
    c_1 = 2 / ((n + 1.3) ** 2 + mueff)
    c_mu = min(1 - c_1, 2 * (mueff - 2 + 1 / mueff) / ((n + 2) ** 2 + mueff))
    d_sigma = 1 + 2 * max(0.0, np.sqrt((mueff - 1) / (n + 1)) - 1) + c_sigma
    expected = n ** 0.5 * (1 - 1 / (4 * n) + 1 / (21 * n ** 2))
    step = (m - s.m) / s.sigma
    p_sigma = (1 - c_sigma) * s.p_sigma + np.sqrt(c_sigma * (2 - c_sigma) * mueff) * (inv_sqrt @ step)
    # at k = 0 the original divides by sqrt(0): inf, so the indicator is 0
    denom = np.sqrt(1 - (1 - c_sigma) ** (2 * k))
    h = 0.0 if denom == 0 else float(np.linalg.norm(p_sigma) / denom / expected
                                     < 1.4 + 2 / (n + 1))
    p_c = (1 - c_c) * s.p_c + h * np.sqrt(c_c * (2 - c_c) * mueff) * step
    art = (selected - s.m).T / s.sigma                    # (10, mu)
    cov = ((1 - c_1 - c_mu) * s.cov
           + c_1 * (np.outer(p_c, p_c) + (1 - h) * c_c * (2 - c_c) * s.cov)
           + c_mu * art @ np.diag(w) @ art.T)
    sigma = s.sigma * np.exp((c_sigma / d_sigma) * (np.linalg.norm(p_sigma) / expected - 1))
    return CmaState(m=m, sigma=float(sigma), cov=cov, p_sigma=p_sigma, p_c=p_c)


def sample(s: CmaState, rng: np.random.Generator, model: ProtocolModel, design: np.ndarray,
           population: int, max_draws: int, block: int = 1000) -> np.ndarray | None:
    """`population` valid children (population, 10) from N(m, sigma^2 C) by rejection, in
    draw order; None if max_draws draws do not give enough (the original's sampling failure)."""
    chol = np.linalg.cholesky(s.sigma ** 2 * s.cov)
    out, drawn = [], 0
    while sum(len(o) for o in out) < population:
        if drawn >= max_draws:
            return None
        k = min(block, max_draws - drawn)
        z = s.m + rng.standard_normal((k, N_COEF)) @ chol.T
        drawn += k
        out.append(z[valid_children(expand(z, design), model, design)])
    return np.concatenate(out)[:population]


def parents(costs: np.ndarray, n_parents: int) -> np.ndarray:
    """(L, 3) children's costs -> indices of the lowest finite totals, ascending (<= n_parents)."""
    total = costs.sum(axis=1)
    finite = np.flatnonzero(np.isfinite(total))
    return finite[np.argsort(total[finite], kind="stable")][:n_parents]


def replay(u: np.ndarray, coefs: np.ndarray, cost: np.ndarray, model: ProtocolModel,
           design: np.ndarray, sigma0: float, n_parents: int) -> CmaState:
    """The final state of a recorded run: its start draw u (3N+1,), every generation's
    children (E, L, 10) and costs (E, L, 3) (NaN: invalid) fed through `update`."""
    s = initial_state(u, model, design, sigma0)
    for k in range(len(coefs)):
        chosen = parents(cost[k], n_parents)
        if len(chosen) == 0:
            raise ValueError(f"generation {k} has no finite cost")
        s = update(s, coefs[k, chosen], cost[k, chosen].sum(axis=1), k)
    return s


# ---------------------------------------------------------------- costs

def _sim_config(base: SimConfig, dt: float, burn_in_frames: int) -> SimConfig:
    return SimConfig(dt=dt, tr=base.tr, n_frames=base.n_frames, burn_in_frames=burn_in_frames,
                     divergence_bound=base.divergence_bound, fcd_window=base.fcd_window,
                     fcd_bins=base.fcd_bins)


def start_state(model: ProtocolModel) -> np.ndarray:
    """(N, V) the original's initial state; FIC's S_E at S_E_ave (fic.py)."""
    x0 = np.array(model.initial_state, float)
    if model.name == "fic":
        x0[0] = fic.excitatory_steady_state()[0]
    return np.tile(x0, (N_REGIONS, 1))


def _theta(name: str, vector: np.ndarray, sc: np.ndarray):
    """card_inputs, or None where FIC's w_IE solve fails (the original's NaN: invalid)."""
    try:
        return card_inputs(name, vector, sc)
    except RuntimeError:
        if name != "fic":
            raise
        return None


def _cost(fc: np.ndarray, cdf: np.ndarray, inputs: TestInputs) -> np.ndarray:
    with jax.enable_x64(True):
        c = delssome_cost(jnp.asarray(fc), jnp.asarray(cdf), jnp.asarray(inputs.fc),
                          jnp.asarray(inputs.fcd_cdf))
        return np.array([float(c.corr), float(c.mean), float(c.ks)])


class EulerCost:
    """The original's Euler cost: n_dup simulations per child at one step size, FC averaged
    over the ones that did not diverge, their FCD histograms summed; NaN if all diverged."""

    def __init__(self, model: ProtocolModel, base: SimConfig, dt: float, burn_in_frames: int,
                 n_dup: int, batch_size: int):
        self.model, self.n_dup, self.batch = model, n_dup, batch_size
        self.cfg = _sim_config(base, dt, burn_in_frames)
        self.simulate = make_batch_simulate(compile_card(load_reference(model.name)), self.cfg)
        w, b = self.cfg.fcd_window, self.cfg.fcd_bins
        self.summarise = jax.jit(lambda y: jax.lax.map(
            lambda one: (functional_connectivity(one), fcd_cdf(one, w, b)), y, batch_size=8))
        self.x0 = start_state(model)

    def __call__(self, vectors: np.ndarray, inputs: TestInputs, key: jax.Array
                 ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """vectors (K, 3N+1) -> costs (K, 3), n_valid (K,), solved (K,) bool (FIC's w_IE).
        Simulation j of child i draws its noise from fold_in(fold_in(key, i), j)."""
        K = len(vectors)
        costs, n_valid = np.full((K, 3), np.nan), np.zeros(K, int)
        inputs_k = [_theta(self.model.name, v, inputs.sc) for v in vectors]
        solved = np.array([t is not None for t in inputs_k])
        jobs = [(i, j) for i in range(K) if solved[i] for j in range(self.n_dup)]
        fc = np.zeros((K, N_REGIONS, N_REGIONS))
        hist = np.zeros((K, self.cfg.fcd_bins))
        for start in range(0, len(jobs), self.batch):
            chunk = jobs[start:start + self.batch]
            padded = chunk + [chunk[-1]] * (self.batch - len(chunk))
            keys = jnp.stack([jax.random.fold_in(jax.random.fold_in(key, i), j) for i, j in padded])
            theta = jnp.asarray(np.stack([inputs_k[i][0] for i, _ in padded]))
            psi = jnp.asarray(np.stack([inputs_k[i][1] for i, _ in padded]))
            out = self.simulate(keys, jnp.asarray(np.tile(self.x0, (len(padded), 1, 1))), theta,
                                psi, jnp.asarray(np.tile(inputs.sc, (len(padded), 1, 1))))
            fcs, cdfs = (np.asarray(a, np.float64) for a in self.summarise(out.observed))
            diverged = np.asarray(out.diverged)
            for r, (i, _) in enumerate(chunk):
                if not diverged[r]:
                    fc[i] += fcs[r]
                    hist[i] += cdfs[r]
                    n_valid[i] += 1
        for i in np.flatnonzero(n_valid):
            costs[i] = _cost(fc[i] / n_valid[i], hist[i], inputs)
        return costs, n_valid, solved


class AnalyticCost:
    """The linearised network's cost: one child (`__call__`, `statistics`: sim/linear.py) or a
    generation at once (`costs`: sim/linear_batch.py, the CMA-ES path; module docstring)."""

    def __init__(self, model: ProtocolModel, base: SimConfig, n_surrogates: int,
                 dt: float | None = None):
        if n_surrogates < 1:
            raise ValueError(f"n_surrogates must be >= 1, found {n_surrogates}")
        self.model, self.n = model, n_surrogates
        self.cfg = _sim_config(base, model.analytic_dt if dt is None else dt, 0)
        self.linear = LinearModel(compile_card(load_reference(model.name)))
        w, b = self.cfg.fcd_window, self.cfg.fcd_bins
        self.cdf = jax.jit(lambda y: fcd_cdf(y, w, b))
        windows = self.cfg.n_frames - w + 1
        self.count = windows * (windows - 1) // 2
        self.x0 = start_state(model)
        self.iu = np.triu_indices(N_REGIONS, 1)
        backend = jax.default_backend()
        if backend not in BATCH:
            raise KeyError(f"no batch size for JAX backend {backend!r} (BATCH: {sorted(BATCH)})")
        self.batch = BatchLinear(self.linear, self.cfg, n_surrogates, *BATCH[backend])
        # the per-child path (a child the batch defers) runs on the CPU whatever the backend:
        # it is one draw at a time, and its fallback runs the noise-free map for SETTLE_S
        # (600,000 steps at 0.5 ms), seconds as a GPU loop
        try:
            self.host = jax.devices("cpu")[0]
        except RuntimeError as e:
            raise RuntimeError(f"the per-child analytic path needs JAX's CPU platform (backend "
                               f"{backend!r}): set JAX_PLATFORMS=cuda,cpu, not cuda") from e

    def statistics(self, vector: np.ndarray, inputs: TestInputs, seed: list[int]
                   ) -> tuple[str, np.ndarray | None, list[np.ndarray]]:
        """(status, analytic FC (N, N) or None, each surrogate's FCD cumulative counts)."""
        with jax.default_device(self.host):
            return self._statistics(vector, inputs, seed)

    def _statistics(self, vector: np.ndarray, inputs: TestInputs, seed: list[int]
                    ) -> tuple[str, np.ndarray | None, list[np.ndarray]]:
        ti = _theta(self.model.name, vector, inputs.sc)
        if ti is None:
            return "fic_unsolved", None, []
        lin = self.linear.linearise(self.x0, ti[0], ti[1], inputs.sc, self.cfg.dt)
        if lin.status != "stable":
            return lin.status, None, []
        fc = np.eye(N_REGIONS)
        fc[self.iu] = analytic_fc(lin)
        fc = fc + np.triu(fc, 1).T
        cdfs = []
        for j in range(self.n):
            y = surrogate(lin, self.cfg, np.random.default_rng([*seed, j]))
            c = np.asarray(self.cdf(jnp.asarray(y, jnp.float32)), np.float64)
            if c[-1] != self.count:                 # a window without variance: NaN FCD values
                return "fcd_short", None, []
            cdfs.append(c)
        return "stable", fc, cdfs

    def __call__(self, vector: np.ndarray, inputs: TestInputs, seed: list[int]
                 ) -> tuple[str, np.ndarray | None]:
        """(status, cost (3,) or None). Surrogate j uses default_rng([*seed, j]); the cost's
        FCD sums the surrogates' histograms."""
        status, fc, cdfs = self.statistics(vector, inputs, seed)
        if fc is None:
            return status, None
        return status, _cost(fc, np.sum(cdfs, axis=0), inputs)

    def costs(self, vectors: np.ndarray, inputs: TestInputs, seed: list[int]
              ) -> tuple[list[str], np.ndarray]:
        """Children (K, 3N+1) -> (statuses, costs (K, 3), NaN where there is none). The batch
        (sim/linear_batch.py) on every child it can take; a deferred child goes through
        `__call__` with seed [*seed, i] (numpy surrogates). A batched child's surrogates use
        the jax.random key of [*seed, i] (`_key`), surrogate j folded in."""
        K = len(vectors)
        status, cost = ["fic_unsolved"] * K, np.full((K, 3), np.nan)
        inputs_k = [_theta(self.model.name, v, inputs.sc) for v in vectors]
        rows = [i for i in range(K) if inputs_k[i] is not None]
        if not rows:
            return status, cost
        base = _key(seed)
        keys = jax.vmap(lambda i: jax.random.fold_in(base, i))(jnp.asarray(rows))
        res = self.batch.statistics(self.x0, np.stack([inputs_k[i][0] for i in rows]),
                                    np.stack([inputs_k[i][1] for i in rows]), inputs.sc, keys)
        for r, i in enumerate(rows):
            if not res.ok[r]:
                status[i], c = self(vectors[i], inputs, [*seed, i])
                if c is not None:
                    cost[i] = c
            elif (res.cdf[r, :, -1] != self.count).any():   # a window without variance
                status[i] = "fcd_short"
            else:
                status[i] = "stable"
                cost[i] = _cost(res.fc[r], res.cdf[r].sum(axis=0), inputs)
        return status, cost


def _key(seed: list[int]) -> jax.Array:
    """A jax.random key from a list of non-negative integers (< 2^32), each folded in."""
    if not seed or any(not 0 <= s < 2 ** 32 for s in seed):
        raise ValueError(f"seed {seed}: expected a non-empty list of integers in [0, 2^32)")
    key = jax.random.key(seed[0])
    for s in seed[1:]:
        key = jax.random.fold_in(key, s)
    return key


# ---------------------------------------------------------------- the protocol

@dataclass
class Evaluators:
    analytic: AnalyticCost
    train: EulerCost       # validation (train_dt)
    fallback: EulerCost    # children without an analytic answer in training (train_dt)
    test: EulerCost


def make_evaluators(cfg: ProtocolConfig, model: ProtocolModel, base: SimConfig,
                    n_surrogates: int) -> Evaluators:
    # validation's simulations per jitted call: the config's batch_size on CPU; a GPU takes the
    # whole validation (epochs x n_dup). Speed and memory only: simulation j of child i draws
    # its own noise whatever the batch
    val_batch = cfg.epochs * cfg.n_dup if jax.default_backend() == "gpu" else cfg.batch_size
    return Evaluators(
        analytic=AnalyticCost(model, base, n_surrogates),
        train=EulerCost(model, base, model.train_dt, model.train_burn_in_frames, cfg.n_dup,
                        val_batch),
        # a generation has few such children (often 1): batches of n_dup pad nothing (a batch
        # of batch_size simulated 10x as much for one child). Same costs: simulation j of
        # child i draws its own noise whatever the batch
        fallback=EulerCost(model, base, model.train_dt, model.train_burn_in_frames, cfg.n_dup,
                           cfg.n_dup),
        # the test simulates one pick at a time: a batch of n_dup wastes no padded simulation
        test=EulerCost(model, base, model.test_dt, model.test_burn_in_frames, cfg.n_dup,
                       cfg.n_dup))


def model_index(cfg: ProtocolConfig, name: str) -> int:
    names = [m.name for m in cfg.models]
    if name not in names:
        raise KeyError(f"model {name!r} not in the config ({names})")
    return names.index(name)


def analytic_costs(ev: Evaluators, vectors: np.ndarray, inputs: TestInputs, seed: list[int],
                   key: jax.Array, simulate: bool = True) -> dict[str, np.ndarray]:
    """Costs of children under the working policy: analytic, else simulated (train_dt). With
    simulate=False a child without an analytic answer keeps a NaN cost (`unanswered`)."""
    K = len(vectors)
    costs = np.full((K, 3), np.nan)
    status = np.zeros(K, np.int8)
    source = np.full(K, SOURCES.index("invalid"), np.int8)
    t0 = time.perf_counter()
    statuses, c = ev.analytic.costs(vectors, inputs, seed)
    for i, st in enumerate(statuses):
        status[i] = STATUSES.index(st)
        if np.isfinite(c[i]).all():
            costs[i], source[i] = c[i], SOURCES.index("analytic")
    t1 = time.perf_counter()
    redo = unanswered(status, source)
    if simulate and len(redo):
        c, n_valid, _ = ev.fallback(vectors[redo], inputs, key)
        for r, i in enumerate(redo):
            if n_valid[r]:
                costs[i], source[i] = c[r], SOURCES.index("simulated")
    return {"cost": costs, "status": status, "source": source, "analytic_s": t1 - t0,
            "simulate_s": time.perf_counter() - t1, "n_simulated": len(redo) if simulate else 0}


def unanswered(status: np.ndarray, source: np.ndarray) -> np.ndarray:
    """Children with no analytic cost that could be simulated (FIC's unsolved w_IE cannot)."""
    return np.flatnonzero((source != SOURCES.index("analytic"))
                          & (status != STATUSES.index("fic_unsolved")))


def redraw_unanswered(coefs: np.ndarray, r: dict, draw, evaluate, max_redraws: int
                      ) -> tuple[np.ndarray, dict] | None:
    """no_answer "redraw": replace every child without an analytic answer by a new child of the
    same distribution, round after round, until all have one.

    coefs (L, 10) and r (analytic_costs with simulate=False) of a generation; draw(n) -> n new
    valid children (n, 10) or None (sample's failure); evaluate(children, round) -> their
    analytic_costs (round 1, 2, ...: distinct random keys). Returns (coefs, r) with the
    replacements in place of the rejected children, r["n_redrawn"] (replacements drawn) and
    r["redrawn_status"] (rejected children per status); None if more than max_redraws
    replacements would be needed or draw fails (the run fails at this generation)."""
    coefs, r = coefs.copy(), {k: np.array(v, copy=True) for k, v in r.items()}
    rejected = np.zeros(len(STATUSES), int)
    n_redrawn, round_ = 0, 0
    while len(miss := unanswered(r["status"], r["source"])):
        if n_redrawn + len(miss) > max_redraws:
            return None
        new = draw(len(miss))
        if new is None:
            return None
        round_ += 1
        rejected += np.bincount(r["status"][miss], minlength=len(STATUSES))
        rr = evaluate(new, round_)
        coefs[miss] = new
        for f in ("cost", "status", "source"):
            r[f][miss] = rr[f]
        r["analytic_s"] = r["analytic_s"] + rr["analytic_s"]
        n_redrawn += len(miss)
    r["n_redrawn"], r["redrawn_status"] = np.array(n_redrawn), rejected
    return coefs, r


def fit(cfg: ProtocolConfig, model: ProtocolModel, ev: Evaluators, design: np.ndarray,
        inputs: dict[str, TestInputs], seed_index: int, log=print, test: bool = True
        ) -> dict[str, np.ndarray]:
    """One CMA-ES run on the train group, its validation and (test=True) test (module
    docstring). With test=False (PNC: no test group) the validation costs only."""
    E, L = cfg.epochs, cfg.population
    if cfg.no_answer not in ("simulate", "redraw"):
        raise ValueError(f"no_answer must be 'simulate' or 'redraw', found {cfg.no_answer!r}")
    if cfg.max_redraws < 0:
        raise ValueError(f"max_redraws must be >= 0, found {cfg.max_redraws}")
    mi = model_index(cfg, model.name)
    root = jax.random.fold_in(jax.random.fold_in(jax.random.key(cfg.seed), mi), seed_index)
    t_start = time.perf_counter()
    for attempt in range(cfg.max_attempts):
        rng = np.random.default_rng([cfg.seed, mi, seed_index, attempt])
        s = initial_state(rng.random(3 * design.shape[0] + 1), model, design, cfg.sigma0)
        rec = {"coefs": np.full((E, L, N_COEF), np.nan), "cost": np.full((E, L, 3), np.nan),
               "status": np.zeros((E, L), np.int8), "source": np.zeros((E, L), np.int8),
               "analytic_s": np.zeros(E), "simulate_s": np.zeros(E), "n_simulated": np.zeros(E, int),
               "n_redrawn": np.zeros(E, int), "redrawn_status": np.zeros((E, len(STATUSES)), int)}
        failed_at = None
        for k in range(E):
            coefs = sample(s, rng, model, design, L, cfg.max_draws)
            if coefs is None:
                failed_at = k
                break
            key = jax.random.fold_in(jax.random.fold_in(jax.random.fold_in(
                root, STAGE["train"]), attempt), k)
            seed_k = [cfg.seed, mi, seed_index, STAGE["train"], attempt, k]
            redraw = cfg.no_answer == "redraw"
            r = analytic_costs(ev, expand(coefs, design), inputs["train"], seed_k, key,
                               simulate=not redraw)
            if redraw:
                out = redraw_unanswered(
                    coefs, r, lambda n: sample(s, rng, model, design, n, cfg.max_draws),
                    lambda c, j: analytic_costs(ev, expand(c, design), inputs["train"],
                                                [*seed_k, j], key, simulate=False),
                    cfg.max_redraws)
                if out is None:
                    log(f"  generation {k}: more than {cfg.max_redraws} children without an "
                        f"analytic answer to replace (or sampling failed)")
                    failed_at = k
                    break
                coefs, r = out
            rec["coefs"][k] = coefs
            for f in ("cost", "status", "source"):
                rec[f][k] = r[f]
            for f in ("analytic_s", "simulate_s", "n_simulated", "n_redrawn", "redrawn_status"):
                if f in r:
                    rec[f][k] = r[f]
            chosen = parents(r["cost"], cfg.parents)
            if len(chosen) == 0:
                failed_at = k
                break
            s = update(s, coefs[chosen], r["cost"][chosen].sum(axis=1), k)
            if k % 10 == 0 or k == E - 1:
                log(f"  epoch {k}: best {r['cost'][chosen[0]].sum():.3f}, simulated "
                    f"{r['n_simulated']}, redrawn {int(r.get('n_redrawn', 0))}, sigma "
                    f"{s.sigma:.3g} [{time.perf_counter() - t_start:.0f}s]")
        if failed_at is None or failed_at > 0:
            break
        log(f"  attempt {attempt} failed in the first generation: restart")
    out = {**rec, "attempt": attempt, "failed_at": -1 if failed_at is None else failed_at,
           "m": s.m, "sigma": s.sigma, "cov": s.cov, "train_s": time.perf_counter() - t_start}
    if failed_at is not None:
        log(f"  run failed at generation {failed_at}")
        return out
    return {**out, **validate_and_test(cfg, ev, design, inputs, rec["coefs"], rec["cost"], mi,
                                       seed_index, root, log, test)}


def best_per_epoch(coefs: np.ndarray, cost: np.ndarray) -> np.ndarray:
    """(E, L, 10), (E, L, 3) -> (E, 10) each generation's lowest finite total."""
    total = cost.sum(axis=2)
    if not np.isfinite(total).any(axis=1).all():
        raise ValueError("a generation has no finite cost")
    return coefs[np.arange(len(coefs)), np.nanargmin(total, axis=1)]


def validate_and_test(cfg: ProtocolConfig, ev: Evaluators, design: np.ndarray,
                      inputs: dict[str, TestInputs], coefs: np.ndarray, cost: np.ndarray,
                      mi: int, seed_index: int, root: jax.Array, log=print, test: bool = True
                      ) -> dict:
    """Validation of each generation's best child, by Euler (the paper's protocol) and by the
    analytic cost (as the paper's Fig. S3 validates by DELSSOME); test of each pick by Euler
    (test=False: no picks, no test)."""
    cand = best_per_epoch(coefs, cost)
    vec = expand(cand, design)
    t0 = time.perf_counter()
    val_euler, _, _ = ev.train(vec, inputs["validation"],
                               jax.random.fold_in(root, STAGE["validation"]))
    t1 = time.perf_counter()
    va = analytic_costs(ev, vec, inputs["validation"],
                        [cfg.seed, mi, seed_index, STAGE["validation"]],
                        jax.random.fold_in(jax.random.fold_in(root, STAGE["validation"]), 1))
    t2 = time.perf_counter()
    val = {"val_coefs": cand, "val_euler": val_euler, "val_analytic": va["cost"],
           "val_analytic_source": va["source"], "val_euler_s": t1 - t0, "val_analytic_s": t2 - t1}
    if not test:
        return val
    picks = {}
    for name, c in (("euler", val_euler), ("analytic", va["cost"])):
        ok = np.isfinite(c.sum(axis=1))
        if not ok.any():
            raise ValueError(f"no finite {name} validation cost")
        picks[name] = int(np.flatnonzero(ok)[np.argmin(c[ok].sum(axis=1))])
    tests = {}
    for name, p in picks.items():
        if name == "analytic" and p == picks["euler"]:
            tests[name] = tests["euler"]
            continue
        c, n_valid, _ = ev.test(vec[p:p + 1], inputs["test"], jax.random.fold_in(
            jax.random.fold_in(root, STAGE["test"]), p))
        tests[name] = c[0]
    t3 = time.perf_counter()
    log(f"  validation picks: euler epoch {picks['euler']} test {tests['euler'].sum():.3f}; "
        f"analytic epoch {picks['analytic']} test {tests['analytic'].sum():.3f}")
    return {**val, "pick_euler": picks["euler"], "pick_analytic": picks["analytic"],
            "test_euler": tests["euler"], "test_analytic": tests["analytic"], "test_s": t3 - t2}


# ---------------------------------------------------------------- E/I ratio (PNC)

class EIRatio:
    """FIC's E/I ratio as the original computes it (CBIG_pFIC_get_EI.get_EI_ratio): n_dup
    simulations of one parameter set at test_dt on the E/I group's SC; in each, S_E and S_I
    averaged over every step of the main loop (the original's t_pre burn-in plus the recorded
    period, after its 5000-step warm-up: here every frame from round(5000 dt / TR) on), and
    their ratio per region; the ratios averaged over the simulations that did not diverge.
    Simulation j draws its noise from fold_in(key, j)."""

    WARM_UP_STEPS = 5000

    def __init__(self, model: ProtocolModel, base: SimConfig, n_dup: int):
        if model.name != "fic":
            raise ValueError(f"the E/I ratio is FIC's (S_E / S_I), not {model.name}'s")
        self.model, self.n_dup = model, n_dup
        self.cfg = _sim_config(base, model.test_dt, model.test_burn_in_frames)
        self.simulate = make_batch_simulate(compile_card(load_reference("fic")), self.cfg,
                                            state_means=True)
        self.x0 = start_state(model)
        self.warm = round(self.WARM_UP_STEPS * self.cfg.dt / self.cfg.tr)
        if self.warm >= self.cfg.burn_in_frames + self.cfg.n_frames:
            raise ValueError(f"warm-up of {self.warm} frames leaves no frame to average")

    def __call__(self, vector: np.ndarray, sc: np.ndarray, key: jax.Array) -> dict[str, np.ndarray]:
        """vector (3N+1,), sc (N, N) rescaled -> ei, s_e, s_i (N,) (NaN if every simulation
        diverged), ei_each (n_dup, N), n_valid."""
        ti = _theta("fic", vector, sc)
        if ti is None:
            raise ValueError("FIC's w_IE solve failed on the E/I group's SC for the chosen set")
        D = self.n_dup
        keys = jnp.stack([jax.random.fold_in(key, j) for j in range(D)])
        out = self.simulate(keys, jnp.asarray(np.tile(self.x0, (D, 1, 1))),
                            jnp.asarray(np.tile(ti[0], (D, 1, 1))), jnp.asarray(np.tile(ti[1], (D, 1))),
                            jnp.asarray(np.tile(sc, (D, 1, 1))))
        means = np.asarray(out.state_mean, np.float64)[:, self.warm:]      # (D, F, N, V)
        ok = ~np.asarray(out.diverged)
        s_e, s_i = means[..., 0].mean(axis=1), means[..., 1].mean(axis=1)  # (D, N)
        ratio = s_e / s_i
        nan = np.full(sc.shape[0], np.nan)
        return {"ei": ratio[ok].mean(axis=0) if ok.any() else nan,
                "s_e": s_e[ok].mean(axis=0) if ok.any() else nan,
                "s_i": s_i[ok].mean(axis=0) if ok.any() else nan,
                "ei_each": ratio, "n_valid": np.array(int(ok.sum()))}


def analytic_ei(ac: AnalyticCost, vector: np.ndarray, sc: np.ndarray) -> tuple[str, np.ndarray]:
    """(status, S_E* / S_I* (N,) at the linearised network's fixed point; NaN unless stable)."""
    ti = _theta(ac.model.name, vector, sc)
    if ti is None:
        return "fic_unsolved", np.full(sc.shape[0], np.nan)
    with jax.default_device(ac.host):
        lin = ac.linear.linearise(ac.x0, ti[0], ti[1], sc, ac.cfg.dt)
    if lin.status != "stable":
        return lin.status, np.full(sc.shape[0], np.nan)
    return "stable", lin.rest[:, 0] / lin.rest[:, 1]


def retest(cfg: ProtocolConfig, model: ProtocolModel, test: EulerCost, design: np.ndarray,
           inputs: TestInputs, coefs: np.ndarray, n_evaluations: int, stream: int
           ) -> np.ndarray:
    """Our test cost (n_sets, n_evaluations, 3) of saved picks (n_sets, 10) by `test` (Euler at
    the test step): the original arms' test parameters under one evaluator. stream separates
    the arms' noise."""
    mi = model_index(cfg, model.name)
    key = jax.random.fold_in(jax.random.fold_in(jax.random.key(cfg.seed), mi), 1000 + stream)
    out = np.full((len(coefs), n_evaluations, 3), np.nan)
    vec = expand(coefs, design)
    for r in range(n_evaluations):
        out[:, r], _, _ = test(vec, inputs, jax.random.fold_in(key, r))
    return out


def accuracy(cfg: ProtocolConfig, model: ProtocolModel, base: SimConfig, design: np.ndarray,
             inputs: TestInputs, recorded_coefs: np.ndarray, recorded_cost: np.ndarray, n: int,
             n_surrogates: int, dts: tuple[float, ...], euler: EulerCost | None, log=print
             ) -> dict[str, np.ndarray]:
    """The analytic cost of n children drawn (seeded) from recorded CMA-ES runs (S, E, L, 10)
    with their recorded costs (S, E, L, 3), as the paper's Fig. 2 scores DELSSOME's prediction
    against the Euler cost. Per map step dt: status, 1 - r, d, each surrogate's KS (n, S) and
    the KS of their summed histograms, seconds per child. euler: our own Euler cost of the
    same children (the recorded cost's noise floor)."""
    mi = model_index(cfg, model.name)
    flat_cost = recorded_cost.reshape(-1, 3)
    finite = np.flatnonzero(np.isfinite(flat_cost.sum(axis=1)))
    pick = np.sort(np.random.default_rng([cfg.seed, mi, 2000]).choice(finite, n, replace=False))
    coefs = recorded_coefs.reshape(-1, N_COEF)[pick]
    vec = expand(coefs, design)
    out = {"index": pick, "coefs": coefs, "recorded": flat_cost[pick], "dts": np.array(dts)}
    for d_i, dt in enumerate(dts):
        ac = AnalyticCost(model, base, n_surrogates, dt)
        res = {"status": np.zeros(n, np.int8), "corr": np.full(n, np.nan),
               "mean": np.full(n, np.nan), "ks_each": np.full((n, n_surrogates), np.nan),
               "ks_sum": np.full(n, np.nan), "seconds": np.zeros(n)}
        for i, v in enumerate(vec):
            t0 = time.perf_counter()
            status, fc, cdfs = ac.statistics(v, inputs, [cfg.seed, mi, 2001, d_i, i])
            res["seconds"][i] = time.perf_counter() - t0
            res["status"][i] = STATUSES.index(status)
            if fc is None:
                continue
            res["ks_each"][i] = [_cost(fc, c, inputs)[2] for c in cdfs]
            res["corr"][i], res["mean"][i], res["ks_sum"][i] = _cost(fc, np.sum(cdfs, axis=0), inputs)
            if i % 100 == 0:
                log(f"  dt {dt}: child {i} [{res['seconds'][:i + 1].sum():.0f}s]")
        out.update({f"dt{d_i}_{k}": v for k, v in res.items()})
    if euler is not None:
        t0 = time.perf_counter()
        key = jax.random.fold_in(jax.random.fold_in(jax.random.key(cfg.seed), mi), 2002)
        out["euler"], out["euler_n_valid"], _ = euler(vec, inputs, key)
        out["euler_seconds"] = np.array(time.perf_counter() - t0)
    return out


def output_path(cfg: ProtocolConfig, model: str, arm: str, seed_index: int) -> Path:
    return cfg.output_dir / f"{model}_{arm}" / f"seed{seed_index:02d}.npz"
