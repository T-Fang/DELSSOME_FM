"""The linearised network (sim/linear.py) for a batch of draws of one card at once: jitted,
vmapped, float64, on any JAX device (CPU or GPU). The hot path of the analytic CMA-ES cost
(sim/protocol.py, architecture.md §7.20).

It computes what linear.py computes, for the draws on linear.py's main path; any other draw is
returned as deferred, for LinearModel.linearise to treat one by one (so linear.py stays the one
definition of every status):

    fixed point    linear.py's search, vectorised: IMPLICIT_STEPS linearly implicit Euler steps
                   of growing size from the simulation's initial state, NEWTON_STEPS Newton
                   steps, the same residual test; Jacobians as linear.jacobian (autodiff, a
                   non-finite entry replaced by its central finite difference, computed only
                   when some draw of the chunk has one). Deferred: the search fails (linear.py
                   then runs the noise-free map)
    linearisation  A, B, C at x*; under Balloon-Windkessel each region's 4 hemodynamic states,
                   linearised at its resting observable, appended as linear.py does. Deferred:
                   a resting flow 1 + o*/GAMMA <= 0, or no noise input
    covariance     S = sum_j M^j Q M^jT of the map M = I + dt A, Q = dt B B^T, by doubling:
                   S <- S + P S P^T, P <- P^2 (P = M^(2^k)), until |P|_F <= DOUBLING_TOL (the
                   tail left out is <= |P|^2 of S). Matrix products only, so it runs on a GPU,
                   where scipy's Schur solver does not; and converging proves the map
                   contracts (linear.py's eigenvalue tests). Deferred: |P| above GROWTH or not
                   finite (the map does not contract), or no convergence in MAX_DOUBLINGS
    FC             C S C^T, normalised. Deferred: a region without variance
    surrogates     linear.surrogate's process: hop = M^n (n steps per frame) as the product
                   of the doubling's powers for the set bits of n; the start and kick
                   covariances S and S - hop S hop^T factored by eigh (eigenvalues at or below
                   1e-12 of the largest dropped, as linear._factor; each eigenvector's largest
                   entry made positive, so a device's eigenvector signs do not change the
                   series); T frames by a scan; each series' FCD by summary.fcd_cdf (float32,
                   matrix products at full float32 precision: no TF32 on a GPU)

Random numbers come from jax.random (one key per draw, folded with the surrogate index), not
numpy's generator: a surrogate here and one from linear.surrogate are different draws of the
same Gaussian process. Results do not depend on the batch size beyond rounding.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from delssome_fm.config import SimConfig
from delssome_fm.sim import observe
from delssome_fm.sim.integrate import steps_per_frame
from delssome_fm.sim.linear import (FD_STEP, FIRST_STEP, IMPLICIT_STEPS, LAST_STEP,
                                    NEWTON_STEPS, RESIDUAL, STATE_BOUND, STEP_GROWTH, LinearModel)

DOUBLING_TOL = 1e-8        # |M^(2^k)|_F at which the covariance's tail (<= its square) is left out
MAX_DOUBLINGS = 50         # 2^50 steps: a slower mode is deferred
GROWTH = 1e12              # |M^(2^k)|_F above this: the map does not contract (deferred)
EIG_FLOOR = 1e-12          # linear._factor's relative eigenvalue floor
FCD_BLOCKS = 7             # the FCD matrix product in 7 x 7 blocks, the upper 28 computed


@dataclass(frozen=True)
class BatchStatistics:
    """Per draw: ok = on the main path (else deferred: every other field is meaningless);
    fc (B, N, N) the analytic FC; cdf (B, n_surrogates, bins) each surrogate's FCD cumulative
    counts; iterations: doublings the batch ran."""

    ok: np.ndarray
    fc: np.ndarray
    cdf: np.ndarray
    iterations: int


def bw_steady_state(u: jax.Array) -> jax.Array:
    """linear.bw_steady_state in jax.numpy: (N,) resting input -> (N, 4) (z, F, V, Q)."""
    F = u / observe.GAMMA
    f = 1.0 + F
    log_v = observe.ALPHA * jnp.log(f)
    log_1m_rho = np.log1p(-observe.RHO)
    e1 = (F * -jnp.expm1(log_1m_rho / f)
          - (1.0 - observe.RHO) * jnp.expm1(-log_1m_rho * F / f)) / observe.RHO
    Q = (e1 + 1.0) * jnp.exp(-(1.0 / observe.ALPHA - 1.0) * log_v) - 1.0
    return jnp.stack([jnp.zeros_like(F), F, jnp.expm1(log_v), Q], axis=-1)


class BatchLinear:
    """Batched analytic statistics of one card: `statistics` per batch of draws."""

    def __init__(self, linear: LinearModel, cfg: SimConfig, n_surrogates: int, chunk: int,
                 fcd_group: int):
        """chunk: draws per jitted call (the last chunk is padded with copies of its last draw,
        so every call has one shape); fcd_group: surrogate series per step of the FCD's
        lax.map. Both set memory and speed only."""
        if n_surrogates < 1 or chunk < 1 or fcd_group < 1:
            raise ValueError(f"n_surrogates {n_surrogates}, chunk {chunk}, fcd_group "
                             f"{fcd_group}: each must be >= 1")
        self.linear, self.cfg, self.n_surrogates = linear, cfg, n_surrogates
        self.chunk, self.fcd_group = chunk, fcd_group
        self.steps = steps_per_frame(cfg)
        k = np.arange(IMPLICIT_STEPS + NEWTON_STEPS)
        self._dts = np.minimum(FIRST_STEP * STEP_GROWTH ** k, LAST_STEP)
        self._newton = k >= IMPLICIT_STEPS
        self._linearise = jax.jit(self._linearise_batch)
        self._doubling = jax.jit(self._doubling_batch)
        self._surrogates = jax.jit(jax.vmap(self._surrogates_one))
        self._fcd = jax.jit(self._fcd_all)

    # ------------------------------------------------------------ the linearisation

    def _jacobian(self, X, alive, theta, psi, sc):
        """(B, n) -> (B, n, n): linear.jacobian per draw. The finite differences are computed
        only if a draw still searched (alive) has a non-finite autodiff entry."""
        L = self.linear
        J = jax.vmap(jax.jacfwd(L.noise_free_fn), in_axes=(0, 0, 0, None))(X, theta, psi, sc)
        bad = ~jnp.isfinite(J)

        def replaced():
            H = FD_STEP * jnp.maximum(jnp.abs(X), 1e-3)
            fd = jax.vmap(L.fd_jac_fn, in_axes=(0, 0, 0, 0, None))(X, H, theta, psi, sc)
            return jnp.where(bad, fd, J)

        return jax.lax.cond((bad & alive[:, None, None]).any(), replaced, lambda: J)

    def _linearise_batch(self, x0, theta, psi, sc):
        """x0 (n,), theta (B, N, P), psi (B, K) -> (ok (B,), M, Q, C): linear.py's search and
        linearisation at its fixed point, for every draw."""
        L = self.linear
        f_all = jax.vmap(L.noise_free_fn, in_axes=(0, 0, 0, None))
        B_, n = theta.shape[0], x0.shape[0]
        eye = jnp.eye(n)

        def step(carry, inp):
            X, ok = carry
            dt, newton = inp
            F = f_all(X, theta, psi, sc)
            J = self._jacobian(X, ok, theta, psi, sc)
            lhs = jnp.where(newton, -J, eye / dt - J)
            X_new = X + jnp.linalg.solve(lhs, F[..., None])[..., 0]
            good = (jnp.isfinite(F).all(1) & jnp.isfinite(J).all((1, 2))
                    & jnp.isfinite(X_new).all(1) & (jnp.abs(X_new).max(1) <= STATE_BOUND))
            ok = ok & good
            return (jnp.where(ok[:, None], X_new, X), ok), None

        X0 = jnp.broadcast_to(x0, (B_, n))
        (X, ok), _ = jax.lax.scan(step, (X0, jnp.ones(B_, bool)),
                                  (jnp.asarray(self._dts), jnp.asarray(self._newton)))
        F, A = f_all(X, theta, psi, sc), self._jacobian(X, ok, theta, psi, sc)
        ok = ok & jnp.isfinite(A).all((1, 2)) & jnp.isfinite(F).all(1)
        scale = jnp.einsum("bij,bj->bi", jnp.abs(A), jnp.abs(X)) + 1e-12
        ok = ok & (jnp.abs(F) <= RESIDUAL * scale).all(1)
        return jax.vmap(self._linearised_one, in_axes=(0, 0, 0, 0, 0, None))(ok, X, A, theta,
                                                                            psi, sc)

    def _linearised_one(self, ok, x, A, theta, psi, sc):
        """One draw at its fixed point x (A = the Jacobian there) -> (ok, M, Q, C)."""
        L = self.linear
        B = jax.jacfwd(lambda nu: L.drift_fn(x, nu, theta, psi, sc))(jnp.zeros_like(x))
        C = jax.jacfwd(L.observe_fn)(x)
        if L.hemo:
            rest = L.observe_fn(x)
            ok = ok & (1.0 + rest / observe.GAMMA > 0).all()
            A, B, C = self._with_hemodynamics(A, B, C, jnp.where(ok, rest, 0.0))
        dt = self.cfg.dt
        M = jnp.eye(A.shape[0]) + dt * A
        noise = jnp.sqrt(dt) * B
        Q = noise @ noise.T
        ok = ok & jnp.isfinite(M).all() & jnp.isfinite(Q).all() & (jnp.abs(B).sum() > 0)
        return ok, M, Q, C

    def _with_hemodynamics(self, A, B, C, rest):
        """linear.LinearModel._with_hemodynamics: append each region's 4 linearised
        Balloon-Windkessel states (block lower triangular: they do not feed back)."""
        N, n = rest.shape[0], A.shape[0]
        s = bw_steady_state(rest)
        bw = self.linear.bw_fn
        Ah = jax.vmap(jax.jacfwd(bw, argnums=0))(s, rest)                       # (N, 4, 4)
        bh = jax.vmap(jax.jacfwd(bw, argnums=1))(s, rest)                       # (N, 4)
        ch = jax.vmap(jax.jacfwd(lambda q: observe.bw_signal(q[None])[0]))(s)  # (N, 4)
        eye_n = jnp.eye(N)
        hemo = (eye_n[:, None, :, None] * Ah[:, :, None, :]).reshape(4 * N, 4 * N)
        drive = (bh[:, :, None] * C[:, None, :]).reshape(4 * N, n)
        A2 = jnp.block([[A, jnp.zeros((n, 4 * N))], [drive, hemo]])
        B2 = jnp.concatenate([B, jnp.zeros((4 * N, B.shape[1]))], axis=0)
        C2 = jnp.concatenate([jnp.zeros((N, n)),
                              (eye_n[:, :, None] * ch[None, :, :]).reshape(N, 4 * N)], axis=1)
        return A2, B2, C2

    def _doubling_batch(self, M, Q):
        """(B, n, n) maps and noise covariances -> (S, hop, ok, iterations), see module
        docstring. The loop runs at least bit_length(steps) times (every power hop needs) and
        until every draw has converged or failed. Under Balloon-Windkessel the map is block
        lower triangular (the hemodynamic states do not feed back) with 4 x 4 blocks on the
        hemodynamic diagonal: the products use that structure (_Hemo; ~5x fewer operations)."""
        ops = self._ops(M.shape[-1])
        bits = self.steps.bit_length()
        P0 = jax.vmap(ops.split)(M)
        hop0 = jax.vmap(ops.identity_like)(P0)
        z = jnp.zeros(M.shape[0], bool)

        def cond(c):
            k, _, _, _, done, failed = c
            return (k < bits) | ((k < MAX_DOUBLINGS) & ~(done | failed).all())

        def body(c):
            k, P, S, hop, done, failed = c
            S = jax.vmap(ops.sandwich_add)(P, S)                          # S + P S P^T
            use = ((self.steps >> jnp.minimum(k, 30)) & 1).astype(bool) & (k < bits)
            hop = jax.tree.map(lambda a, b: jnp.where(use, a, b), jax.vmap(ops.mul)(hop, P), hop)
            P = jax.vmap(ops.mul)(P, P)
            norm = jax.vmap(ops.norm)(P)
            failed = failed | ~jnp.isfinite(norm) | (norm > GROWTH)
            done = done | ((norm <= DOUBLING_TOL) & ~failed)
            return k + 1, P, S, hop, done, failed

        k, _, S, hop, done, failed = jax.lax.while_loop(cond, body, (0, P0, Q, hop0, z, z))
        S = (S + jnp.swapaxes(S, -1, -2)) / 2
        finite = jax.tree.reduce(lambda a, b: a & b,
                                 jax.tree.map(lambda a: jnp.isfinite(a).all(axis=tuple(range(1, a.ndim))), hop))
        ok = done & ~failed & jnp.isfinite(S).all(axis=(-2, -1)) & finite
        return S, hop, ok, k

    def _ops(self, size: int):
        """The products for a system of `size` states: n = N V model states, + 4 N hemodynamic
        ones under Balloon-Windkessel (structured, _Hemo), else dense."""
        if not self.linear.hemo:
            return _Dense()
        N = size // (self.linear.V + 4)
        return _Hemo(size - 4 * N, N)

    def _surrogates_one(self, ok, S, hop, C, key):
        """One draw: (analytic FC (N, N), variance ok, surrogate series (n_surrogates, T, N)).
        hop is in the doubling's form (_Dense or _Hemo). A deferred draw's S and hop are
        replaced by I and 0 first (no NaN through eigh)."""
        ops = self._ops(S.shape[0])
        S = jnp.where(ok, S, jnp.eye(S.shape[0]))
        hop = jax.tree.map(lambda a: jnp.where(ok, a, 0.0), hop)
        cov = C @ S @ C.T
        var = jnp.diagonal(cov)
        var_ok = jnp.isfinite(var).all() & (var > 0).all()
        sd = jnp.sqrt(jnp.where(var_ok, var, 1.0))
        fc = cov / jnp.outer(sd, sd)
        start = _factor(S)
        kick = _factor(S - ops.sandwich(hop, S))
        read = ops.reader(C)
        T, n = self.cfg.n_frames, S.shape[0]

        def one(j):
            k0, k1 = jax.random.split(jax.random.fold_in(key, j))
            # float32 normals (3.5x cheaper; a random draw needs no more precision)
            z0 = start @ jax.random.normal(k0, (n,), jnp.float32).astype(S.dtype)
            xi = jax.random.normal(k1, (T - 1, n), jnp.float32).astype(S.dtype)
            kicks = xi @ kick.T                                              # (T-1, n)

            def frame(z, e):
                return ops.apply(hop, z) + e, ops.read(read, z)

            zT, ys = jax.lax.scan(frame, z0, kicks)
            return jnp.concatenate([ys, ops.read(read, zT)[None]], axis=0)  # (T, N)

        return fc, var_ok, jax.vmap(one)(jnp.arange(self.n_surrogates))

    def _fcd_all(self, series):
        """(G, T, N) float64 series -> (G, bins) FCD cumulative counts, fcd_group at a time
        (fcd_counts: summary.fcd_cdf's statistic, computed faster)."""
        w, b = self.cfg.fcd_window, self.cfg.fcd_bins
        return jax.lax.map(lambda y: fcd_counts(y, w, b), series,
                           batch_size=min(self.fcd_group, series.shape[0]))

    # ------------------------------------------------------------ the batch

    def statistics(self, x0: np.ndarray, theta: np.ndarray, psi: np.ndarray, sc: np.ndarray,
                   keys: jax.Array) -> BatchStatistics:
        """
        x0:    (N, V)     where the simulation starts (shared)
        theta: (B, N, P)  regional parameters;  psi: (B, K) global parameters
        sc:    (N, N)     connectivity as the simulator sees it (shared)
        keys:  (B,)       one jax.random key per draw (its surrogates fold in their index)
        """
        B = theta.shape[0]
        if psi.shape[0] != B or keys.shape[0] != B:
            raise ValueError(f"theta {theta.shape}, psi {psi.shape}, keys {keys.shape}: "
                             "expected one row per draw")
        parts, iterations = [], 0
        for start in range(0, B, self.chunk):
            idx = np.minimum(np.arange(start, start + self.chunk), B - 1)   # pad: repeat the last
            parts.append(self._chunk(x0, theta[idx], psi[idx], sc, keys[idx]))
            iterations = max(iterations, parts[-1][3])
        cat = lambda i: np.concatenate([p[i] for p in parts])[:B]        # noqa: E731
        return BatchStatistics(cat(0), cat(1), cat(2), iterations)

    def _chunk(self, x0, theta, psi, sc, keys):
        with jax.enable_x64(True):
            f64 = lambda a: jnp.asarray(np.asarray(a, np.float64))      # noqa: E731
            ok, M, Q, C = self._linearise(f64(x0).reshape(-1), f64(theta), f64(psi), f64(sc))
            S, hop, done, k = self._doubling(M, Q)
            ok = ok & done
            fc, var_ok, series = self._surrogates(ok, S, hop, C, keys)
            cdf = self._fcd(series.reshape(-1, *series.shape[2:]))
            cdf = cdf.reshape(series.shape[0], self.n_surrogates, -1)
            return np.asarray(ok & var_ok), np.asarray(fc), np.asarray(cdf), int(k)


def _factor(cov: jax.Array) -> jax.Array:
    """linear._factor with a fixed shape: F (n, n), F F^T = cov, columns of eigenvalues at or
    below EIG_FLOOR of the largest zeroed; each column's largest-magnitude entry positive."""
    w, v = jnp.linalg.eigh((cov + cov.T) / 2)
    keep = w > EIG_FLOOR * w.max()
    sign = jnp.sign(jnp.take_along_axis(v, jnp.argmax(jnp.abs(v), axis=0)[None], axis=0))
    return v * jnp.where(sign == 0, 1.0, sign) * jnp.where(keep, jnp.sqrt(jnp.where(keep, w, 0.0)), 0.0)


def fcd_counts(y: jax.Array, window: int, bins: int) -> jax.Array:
    """summary.fcd_cdf's statistic for a float64 series y (T, N), faster: (bins,) cumulative
    counts of the strict upper triangle of the FCD matrix over [-1, 1].

    The windows' FC from running sums in float64 (a window's sums are differences of prefix
    sums: O(T N^2), not O(W window N^2)); the FCD's matrix product in float32 at full precision
    (as summary.fcd_cdf, which casts the series to float32 first; no TF32 on a GPU), only its
    upper blocks (FCD_BLOCKS^2 blocks, (FCD_BLOCKS + 1) / 2 FCD_BLOCKS of them computed); the
    histogram by direct bin index. Values differ from summary.fcd_cdf's by rounding only, so a
    value within rounding of a bin edge can land in the next bin (tests/test_linear_batch.py
    bounds the difference)."""
    T, N = y.shape
    W = T - window + 1
    rows, cols = np.triu_indices(N, 1)
    # the barriers keep XLA from fusing the stages (fused, the CPU version is ~20% slower);
    # they change no value
    bar = jax.lax.optimization_barrier
    sums = bar(_prefix_sums(bar(jnp.concatenate([y, y * y, y[:, rows] * y[:, cols]], axis=1))))
    s = bar((sums[window:] - sums[:W]) / window)                    # (W, 2N + E) window means
    mean, sq, cross = s[:, :N], s[:, N:2 * N], s[:, 2 * N:]
    var = sq - mean * mean
    fc = (cross - mean[:, rows] * mean[:, cols]) / jnp.sqrt(var[:, rows] * var[:, cols])
    centred = fc - fc.mean(axis=1, keepdims=True)
    z = (centred / jnp.sqrt(jnp.sum(centred * centred, axis=1, keepdims=True))).astype(jnp.float32)
    edges = np.linspace(0, W, FCD_BLOCKS + 1).astype(int)
    values = []
    with jax.default_matmul_precision("float32"):
        for a in range(FCD_BLOCKS):
            za = z[edges[a]:edges[a + 1]]
            for b in range(a, FCD_BLOCKS):
                g = za @ z[edges[b]:edges[b + 1]].T
                if a == b:
                    i, j = np.triu_indices(g.shape[0], 1)
                    g = g[i, j]
                values.append(g.reshape(-1))
    v = jnp.concatenate(values)
    inside = (v >= -1.0) & (v <= 1.0)
    idx = jnp.clip(jnp.floor((v + 1.0) * (bins / 2.0)).astype(jnp.int32), 0, bins - 1)
    counts = jnp.bincount(jnp.where(inside, idx, bins), length=bins + 1)[:bins]
    return jnp.cumsum(counts)


def _prefix_sums(a: jax.Array) -> jax.Array:
    """(T, E) -> (T + 1, E) prefix sums with a leading zero row. On CPU a row-by-row scan
    (XLA's cumsum there is 3-4x slower); elsewhere jnp.cumsum. Equal to rounding."""
    if jax.default_backend() == "cpu":
        _, out = jax.lax.scan(lambda c, r: (c + r, c + r), jnp.zeros(a.shape[1], a.dtype), a)
    else:
        out = jnp.cumsum(a, axis=0)
    return jnp.concatenate([jnp.zeros((1, a.shape[1]), a.dtype), out])


class _Dense:
    """Doubling products of a dense map (P is one (n, n) matrix)."""

    @staticmethod
    def split(M):
        return M

    @staticmethod
    def identity_like(P):
        return jnp.eye(P.shape[-1], dtype=P.dtype)

    @staticmethod
    def mul(P, R):
        return P @ R

    @staticmethod
    def sandwich(P, S):
        return P @ S @ P.T

    def sandwich_add(self, P, S):
        return S + self.sandwich(P, S)

    @staticmethod
    def apply(P, z):
        return P @ z

    @staticmethod
    def reader(C):
        return C

    @staticmethod
    def read(R, z):
        return R @ z

    @staticmethod
    def norm(P):
        return jnp.sqrt(jnp.sum(P * P))

    @staticmethod
    def dense(P):
        return P


class _Hemo:
    """Doubling products of a map [[P11, 0], [P21, P22]] (model states first, n of them; then
    4 hemodynamic states per region, P22 block diagonal with N blocks of 4 x 4), held as the
    tuple (P11 (n, n), P21 (4N, n), P22 (N, 4, 4)). Powers of such a map keep the form."""

    def __init__(self, n: int, N: int):
        self.n, self.N = n, N

    def split(self, M):
        n, N = self.n, self.N
        blocks = M[n:, n:].reshape(N, 4, N, 4)
        P22 = jnp.moveaxis(jnp.diagonal(blocks, axis1=0, axis2=2), -1, 0)    # (N, 4, 4)
        return M[:n, :n], M[n:, :n], P22

    def identity_like(self, P):
        return (jnp.eye(self.n, dtype=P[0].dtype), jnp.zeros_like(P[1]),
                jnp.broadcast_to(jnp.eye(4, dtype=P[0].dtype), P[2].shape))

    def _bd(self, P22, X):
        """blockdiag(P22) @ X for X (4N, k)."""
        return jnp.einsum("iab,ibk->iak", P22, X.reshape(self.N, 4, -1)).reshape(4 * self.N, -1)

    def _bdT(self, X, P22):
        """X @ blockdiag(P22)^T for X (k, 4N)."""
        return jnp.einsum("kib,iab->kia", X.reshape(-1, self.N, 4), P22).reshape(-1, 4 * self.N)

    def mul(self, P, R):
        P11, P21, P22 = P
        R11, R21, R22 = R
        return P11 @ R11, P21 @ R11 + self._bd(P22, R21), jnp.einsum("iab,ibc->iac", P22, R22)

    def sandwich(self, P, S):
        """P S P^T for a dense symmetric S (n + 4N, n + 4N)."""
        n = self.n
        P11, P21, P22 = P
        S11, S21, S22 = S[:n, :n], S[n:, :n], S[n:, n:]
        U = P21 @ S11 + self._bd(P22, S21)                  # (P S)_21
        V = P21 @ S21.T + self._bd(P22, S22)                # (P S)_22
        T11 = P11 @ S11 @ P11.T
        T21 = U @ P11.T
        T22 = U @ P21.T + self._bdT(V, P22)
        return jnp.block([[T11, T21.T], [T21, T22]])

    def sandwich_add(self, P, S):
        return S + self.sandwich(P, S)

    def apply(self, P, z):
        """P z for a state vector z (n + 4N,)."""
        P11, P21, P22 = P
        z1, z2 = z[:self.n], z[self.n:]
        hemo = jnp.einsum("iab,ib->ia", P22, z2.reshape(self.N, 4)).reshape(-1)
        return jnp.concatenate([P11 @ z1, P21 @ z1 + hemo])

    def reader(self, C):
        """The BOLD read-out's 4 weights per region (N, 4): Balloon-Windkessel's signal depends
        on the hemodynamic states only (C's model-state columns are zero by construction)."""
        blocks = C[:, self.n:].reshape(self.N, self.N, 4)
        return blocks[jnp.arange(self.N), jnp.arange(self.N)]

    def read(self, R, z):
        return jnp.sum(R * z[self.n:].reshape(self.N, 4), axis=1)

    @staticmethod
    def norm(P):
        return jnp.sqrt(sum(jnp.sum(a * a) for a in P))

    def dense(self, P):
        P11, P21, P22 = P
        eye = jnp.eye(self.N, dtype=P11.dtype)
        P22d = (eye[:, None, :, None] * P22[:, :, None, :]).reshape(4 * self.N, 4 * self.N)
        return jnp.block([[P11, jnp.zeros((self.n, 4 * self.N), P11.dtype)], [P21, P22d]])
