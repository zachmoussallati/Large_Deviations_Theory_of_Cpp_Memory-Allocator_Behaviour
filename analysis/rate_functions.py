"""Rate function estimation for the large deviations allocator paper.

Implements the parametric (tilted-matrix Perron-Frobenius) and non-parametric
(empirical MGF / Legendre-Fenchel) estimators described in §6.3-6.4 of
paper1.tex, plus HMM fitting (§6.2), autocorrelation (§6.2), and SLA
analysis (§5.2). Persists results to ``data/derived/{name}_*.npz`` so the
plotting script can run independently.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM
from scipy.optimize import curve_fit, minimize_scalar
from scipy.special import logsumexp
from scipy.stats import kstest

ALLOCATORS = ["std", "pool", "arena", "pmr"]
SLA_DELTA = 1e-4
SLA_THRESHOLDS_NS = [100.0, 200.0, 500.0, 1000.0]


@dataclass
class HMMFit:
    P_hat: np.ndarray          # (4,4) transition matrix
    means: np.ndarray          # (4,) state means in log-latency space
    variances: np.ndarray      # (4,) state variances
    pi_hat: np.ndarray         # (4,) stationary distribution
    states: np.ndarray         # Viterbi-decoded state sequence (in observation space)
    converged: bool
    ks_pvalues: np.ndarray     # KS p-value per state


def stationary_distribution(P: np.ndarray) -> np.ndarray:
    """Left-eigenvector of P with eigenvalue 1, normalised to sum to 1."""
    vals, vecs = np.linalg.eig(P.T)
    idx = int(np.argmin(np.abs(vals - 1.0)))
    pi = np.real(vecs[:, idx])
    pi = pi / pi.sum()
    return np.maximum(pi, 0.0)


def autocorr(x: np.ndarray, max_lag: int = 200) -> np.ndarray:
    """Sample autocorrelation R(tau) for tau = 1..max_lag."""
    x = x - x.mean()
    var = np.dot(x, x)
    if var == 0:
        return np.zeros(max_lag)
    out = np.empty(max_lag)
    for tau in range(1, max_lag + 1):
        out[tau - 1] = np.dot(x[:-tau], x[tau:]) / var
    return out


def fit_autocorr_envelope(R: np.ndarray) -> tuple[float, float]:
    """Fit R(tau) = a * exp(-tau / tau0). Returns (a, tau0)."""
    tau = np.arange(1, len(R) + 1, dtype=float)
    # Only fit positive R values to keep the log well-defined.
    mask = R > 1e-6
    if mask.sum() < 5:
        return float(R[0]) if len(R) else 1.0, float("inf")
    try:
        popt, _ = curve_fit(
            lambda t, a, tau0: a * np.exp(-t / tau0),
            tau[mask], R[mask],
            p0=[max(R[0], 1e-3), 20.0],
            maxfev=5000,
        )
        return float(popt[0]), float(popt[1])
    except Exception:
        return float(R[0]), float("inf")


def fit_hmm(latency_ns: np.ndarray, n_components: int = 4,
            train_max: int = 100_000) -> HMMFit:
    """Fit a Gaussian HMM in log-latency space.

    HMM training is O(K^2 * N) per iter; subsample to ``train_max`` observations
    for the fit, then Viterbi-decode the full sequence.
    """
    log_lat = np.log(np.maximum(latency_ns, 1e-3)).reshape(-1, 1)
    if log_lat.shape[0] > train_max:
        # Take a contiguous block to preserve transition statistics.
        train = log_lat[:train_max]
    else:
        train = log_lat
    model = GaussianHMM(
        n_components=n_components,
        covariance_type="diag",
        n_iter=30,
        tol=1e-2,
        random_state=0,
        verbose=False,
    )
    model.fit(train)
    states = model.predict(log_lat)

    P_hat = np.array(model.transmat_)
    means = np.array(model.means_).flatten()
    cov = np.array(model.covars_)
    if cov.ndim == 3:
        variances = np.array([float(c[0, 0]) for c in cov])  # full
    else:
        variances = cov.reshape(n_components, -1)[:, 0]  # diag/spherical
    pi_hat = stationary_distribution(P_hat)

    # KS test: within-state residuals vs N(0,1).
    ks_p = np.zeros(n_components)
    for i in range(n_components):
        mask = states == i
        if mask.sum() < 8:
            ks_p[i] = np.nan
            continue
        z = (log_lat[mask, 0] - means[i]) / np.sqrt(max(variances[i], 1e-12))
        ks_p[i] = float(kstest(z, "norm").pvalue)

    return HMMFit(
        P_hat=P_hat,
        means=means,
        variances=variances,
        pi_hat=pi_hat,
        states=states,
        converged=bool(model.monitor_.converged),
        ks_pvalues=ks_p,
    )


def state_log_mgf(latency_ns: np.ndarray, states: np.ndarray, theta: float, n_states: int = 4) -> np.ndarray:
    """log M_i(theta) per state, computed via logsumexp for stability."""
    out = np.full(n_states, -np.inf)
    for i in range(n_states):
        mask = states == i
        if not np.any(mask):
            out[i] = 0.0  # degenerate but harmless
            continue
        L = latency_ns[mask]
        out[i] = logsumexp(theta * L) - np.log(L.size)
    return out


def perron_eigenvalue(M: np.ndarray) -> float:
    """Spectral radius of a small non-negative matrix."""
    vals = np.linalg.eigvals(M)
    return float(np.max(np.real(vals)))


def parametric_lambda(latency_ns: np.ndarray, states: np.ndarray, P_hat: np.ndarray,
                      theta_grid: np.ndarray, log_M_cap: float = 30.0) -> np.ndarray:
    """Lambda(theta) = log rho(P(theta)_ij = P_hat_ij * M_i(theta)) on the grid.

    ``log_M_cap`` bounds the per-state log MGF so a handful of extreme outliers
    cannot drive Lambda(theta) to numerical infinity. Theta values where any
    finite state's log MGF exceeds the cap are marked NaN.
    """
    n_states = P_hat.shape[0]
    out = np.full(theta_grid.size, np.nan)
    for k, th in enumerate(theta_grid):
        log_M = state_log_mgf(latency_ns, states, th, n_states)
        finite = np.isfinite(log_M)
        if not finite.any():
            continue
        log_max = log_M[finite].max()
        if log_max > log_M_cap:
            continue
        scaled = P_hat * np.exp(log_M)[:, None]
        rho = perron_eigenvalue(scaled)
        if rho <= 0 or not np.isfinite(rho):
            continue
        out[k] = float(np.log(rho))
    return out


def adaptive_theta_grid(latency_ns: np.ndarray, states: np.ndarray, n_states: int = 4,
                        n_points: int = 500, log_M_cap: float = 30.0) -> np.ndarray:
    """Build a theta grid bounded by where the per-state empirical MGF stays finite.

    Bisects to find the largest |theta| at which max_i log M_i(theta) <= log_M_cap.
    Symmetric around 0.
    """
    Lmax = float(np.percentile(latency_ns, 99.99))
    if Lmax <= 0:
        Lmax = max(float(latency_ns.mean()), 1.0)

    def max_log_M(theta: float) -> float:
        log_M = state_log_mgf(latency_ns, states, theta, n_states)
        finite = np.isfinite(log_M)
        return float(log_M[finite].max()) if finite.any() else np.inf

    # Find theta+ via bisection.
    lo, hi = 0.0, 50.0 / Lmax
    while max_log_M(hi) <= log_M_cap and hi < 1.0:
        hi *= 2.0
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if max_log_M(mid) <= log_M_cap:
            lo = mid
        else:
            hi = mid
    theta_plus = max(lo, 1e-6)

    # Find theta- (negative side, MGF stays bounded by exp(0)=1 for negative theta and positive L,
    # but enforce same magnitude for symmetry around 0).
    theta_minus = -theta_plus
    return np.linspace(theta_minus, theta_plus, n_points)


def legendre_transform(theta: np.ndarray, lam: np.ndarray, ell_grid: np.ndarray) -> np.ndarray:
    """I(ell) = sup_theta(theta * ell - Lambda(theta)) on the (theta, lam) sample."""
    mask = np.isfinite(lam)
    if mask.sum() < 3:
        return np.full(ell_grid.size, np.nan)
    th = theta[mask]
    L = lam[mask]
    out = np.empty(ell_grid.size)
    for k, ell in enumerate(ell_grid):
        out[k] = float(np.max(th * ell - L))
    return out


def state_specific_rate(latency_ns: np.ndarray, states: np.ndarray, ell_grid: np.ndarray,
                        n_states: int = 4, log_M_cap: float = 30.0) -> np.ndarray:
    """Lambda_i*(ell) = sup_{theta>0}(theta*ell - log M_i(theta)) per state.

    Caps the per-state empirical MGF at ``log_M_cap`` to avoid the few
    extreme outliers dominating the supremum.
    """
    out = np.full((n_states, ell_grid.size), np.inf)
    for i in range(n_states):
        mask = states == i
        if mask.sum() < 32:
            continue
        L = latency_ns[mask]
        Lmax = float(np.percentile(L, 99.99))
        if Lmax <= 0:
            continue
        # Bisect for theta_max where log M_i(theta) <= log_M_cap.
        def log_M(theta):
            return float(logsumexp(theta * L) - np.log(L.size))
        lo, hi = 0.0, 50.0 / Lmax
        while log_M(hi) <= log_M_cap and hi < 1.0:
            hi *= 2.0
        for _ in range(30):
            mid = 0.5 * (lo + hi)
            if log_M(mid) <= log_M_cap:
                lo = mid
            else:
                hi = mid
        theta_max = max(lo, 1e-9)
        theta_grid = np.linspace(1e-9, theta_max, 200)
        # Vectorised: log M(theta) = logsumexp(theta * L) - log n.
        # Chunked to keep memory reasonable.
        log_M_arr = np.empty_like(theta_grid)
        for kk, t in enumerate(theta_grid):
            log_M_arr[kk] = logsumexp(t * L) - np.log(L.size)
        for k, ell in enumerate(ell_grid):
            out[i, k] = float(np.max(theta_grid * ell - log_M_arr))
    return out


def nonparametric_lambda(per_run_total: np.ndarray, n: int, theta_grid: np.ndarray) -> np.ndarray:
    """Lambda_hat_n(theta) = (1/n) * log( (1/M) sum exp(theta * S_n^(m)) )."""
    M = per_run_total.size
    out = np.full(theta_grid.size, np.nan)
    for k, th in enumerate(theta_grid):
        # logsumexp keeps overflow at bay even for large theta * S.
        lse = logsumexp(th * per_run_total)
        out[k] = (lse - np.log(M)) / n
    return out


def nonparametric_band(per_run_total: np.ndarray, n: int, theta_grid: np.ndarray,
                       ell_grid: np.ndarray, n_boot: int = 500, rng=None) -> tuple[np.ndarray, np.ndarray]:
    """Bootstrap 2.5/97.5 percentiles of I_hat(ell) over runs."""
    if rng is None:
        rng = np.random.default_rng(0)
    M = per_run_total.size
    samples = np.empty((n_boot, ell_grid.size))
    for b in range(n_boot):
        idx = rng.integers(0, M, size=M)
        boot_total = per_run_total[idx]
        lam_b = nonparametric_lambda(boot_total, n, theta_grid)
        samples[b] = legendre_transform(theta_grid, lam_b, ell_grid)
    lo = np.nanpercentile(samples, 2.5, axis=0)
    hi = np.nanpercentile(samples, 97.5, axis=0)
    return lo, hi


def build_theta_grid(latency_ns: np.ndarray, n_points: int = 2000) -> np.ndarray:
    """Theta grid scaled inversely with latency magnitude.

    Paper specifies theta in [-50, 50] but that overflows for ns-scale L. We
    rescale: theta_max = 50 / L_99.9, which keeps theta * L within sane range.
    Use ``adaptive_theta_grid`` when state assignments are available for a
    better data-driven bound.
    """
    Lref = float(np.percentile(latency_ns, 99.9))
    if Lref <= 0:
        Lref = float(latency_ns.mean()) or 1.0
    return np.linspace(-50.0 / Lref, 50.0 / Lref, n_points)


def empirical_tail(latency_ns: np.ndarray, ell_grid: np.ndarray) -> np.ndarray:
    """log P(L > ell) from the empirical CDF."""
    sorted_lat = np.sort(latency_ns)
    n = sorted_lat.size
    out = np.full(ell_grid.size, -np.inf)
    for k, ell in enumerate(ell_grid):
        idx = np.searchsorted(sorted_lat, ell, side="right")
        count = n - idx
        if count > 0:
            out[k] = float(np.log(count / n))
    return out


def analyse_one(name: str, data_dir: Path, out_dir: Path) -> dict:
    lat_csv = data_dir / f"{name}_latencies.csv"
    sum_csv = data_dir / f"{name}_summary.csv"
    if not lat_csv.exists() or not sum_csv.exists():
        print(f"[{name}] missing CSVs, skipping")
        return {}

    print(f"[{name}] loading {lat_csv}")
    df = pd.read_csv(lat_csv)
    summary = pd.read_csv(sum_csv)

    latency = df["latency_ns"].to_numpy(dtype=np.float64)
    # Guard against zero/negative readings from coarse timer fallback.
    latency = np.maximum(latency, 0.5)

    print(f"[{name}] n={latency.size}, mean={latency.mean():.2f} ns, "
          f"p99={np.percentile(latency, 99):.2f} ns, "
          f"p99.99={np.percentile(latency, 99.99):.2f} ns")

    # 1. Autocorrelation (use first run for a clean correlated sequence).
    first_run = df[df["run_id"] == df["run_id"].iloc[0]]["latency_ns"].to_numpy(dtype=np.float64)
    R = autocorr(first_run, max_lag=200)
    a_fit, tau0_fit = fit_autocorr_envelope(R)

    # 2. HMM fit on log-latency.
    print(f"[{name}] fitting HMM...")
    hmm = fit_hmm(latency)
    print(f"[{name}] HMM converged={hmm.converged}, "
          f"P_hat diag={np.diag(hmm.P_hat).round(3).tolist()}")

    # 3. Parametric rate function.
    print(f"[{name}] computing parametric rate function...")
    # Adaptive theta grid: bounded by where the per-state empirical MGF is
    # finite, so a few extreme outliers don't drive Lambda(theta) to infinity.
    theta_grid = adaptive_theta_grid(latency, hmm.states)
    print(f"[{name}] theta grid range: [{theta_grid[0]:.4g}, {theta_grid[-1]:.4g}]")
    lam_param = parametric_lambda(latency, hmm.states, hmm.P_hat, theta_grid)

    ell_min = float(latency.mean())
    ell_max = float(np.percentile(latency, 99.999))
    if ell_max <= ell_min:
        ell_max = ell_min * 4 + 1
    ell_grid = np.linspace(ell_min, ell_max, 400)
    I_param = legendre_transform(theta_grid, lam_param, ell_grid)
    # I_param >= 0 mathematically; clamp tiny numerical undershoots.
    I_param = np.maximum(I_param, 0.0)

    state_rates = state_specific_rate(latency, hmm.states, ell_grid)
    I_eff = np.min(state_rates, axis=0)
    I_eff = np.maximum(I_eff, 0.0)

    # Oracle parametric: same calculation using the TRUE workload state
    # (markov_state column) and an empirical estimate of P from state transitions.
    if "markov_state" in df.columns:
        true_states = (df["markov_state"].to_numpy(dtype=int) - 1)
        # Empirical transition matrix from observed state sequence.
        P_true = np.zeros((4, 4))
        a, b = true_states[:-1], true_states[1:]
        for i in range(4):
            mask = a == i
            if mask.any():
                for j in range(4):
                    P_true[i, j] = float(np.mean(b[mask] == j))
        oracle_theta_grid = adaptive_theta_grid(latency, true_states)
        lam_oracle = parametric_lambda(latency, true_states, P_true, oracle_theta_grid)
        I_oracle = np.maximum(legendre_transform(oracle_theta_grid, lam_oracle, ell_grid), 0.0)
        # Per-allocation rate function from oracle states.
        oracle_state_rates = state_specific_rate(latency, true_states, ell_grid)
        I_eff_oracle = np.maximum(np.min(oracle_state_rates, axis=0), 0.0)
    else:
        oracle_theta_grid = theta_grid
        lam_oracle = np.full_like(lam_param, np.nan)
        I_oracle = np.full_like(I_param, np.nan)
        P_true = np.full_like(hmm.P_hat, np.nan)
        oracle_state_rates = np.full_like(state_rates, np.nan)
        I_eff_oracle = np.full_like(I_eff, np.nan)

    # 4. Non-parametric rate function from per-run total latencies.
    n_per_run = int(df.groupby("run_id").size().iloc[0])
    per_run_total = summary["total_latency_ns"].to_numpy(dtype=np.float64)
    np_theta_max = 50.0 / max(per_run_total.max(), 1.0)
    np_theta_grid = np.linspace(-np_theta_max, np_theta_max, 1000)
    lam_nonparam = nonparametric_lambda(per_run_total, n_per_run, np_theta_grid)
    # Nonparam I is in units of (per-run-total) space; rescale via mean ell.
    # Since S_n / n -> mean L, we use ell as the per-allocation latency: I(ell)
    # for the empirical-mean LDP applies directly at the allocation scale.
    I_nonparam = legendre_transform(np_theta_grid, lam_nonparam, ell_grid)
    band_lo, band_hi = nonparametric_band(per_run_total, n_per_run, np_theta_grid, ell_grid, n_boot=300)

    # 5. SLA analysis. Use the parametric Markov rate function (oracle when
    # true workload states are available, else HMM-derived I_param). The
    # paper's Definition 5.4 SLA test: I(ell*) >= log(1/delta).
    log_inv_delta = float(np.log(1.0 / SLA_DELTA))
    I_for_sla = I_oracle if np.any(np.isfinite(I_oracle)) else I_param
    sla_rows = []
    for ell_star in SLA_THRESHOLDS_NS:
        I_at = float(np.interp(ell_star, ell_grid, I_for_sla))
        sla_rows.append({
            "allocator": name,
            "ell_star_ns": ell_star,
            "I_param": I_at,
            "log_inv_delta": log_inv_delta,
            "margin": I_at - log_inv_delta,
        })

    # 6. Empirical tail for figure 6.
    log_tail = empirical_tail(latency, ell_grid)

    # 7. Time series for figure 9 (first 5000 of run 0).
    ts_n = min(5000, first_run.size)
    ts_latency = first_run[:ts_n]
    ts_states = hmm.states[:ts_n]

    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_dir / f"{name}_derived.npz",
        # autocorrelation
        R_tau=R, autocorr_a=a_fit, autocorr_tau0=tau0_fit,
        # HMM
        P_hat=hmm.P_hat, hmm_means=hmm.means, hmm_vars=hmm.variances,
        pi_hat=hmm.pi_hat, ks_pvalues=hmm.ks_pvalues,
        hmm_converged=np.array(hmm.converged),
        # parametric rate function (HMM states)
        theta_grid=theta_grid, lam_param=lam_param,
        ell_grid=ell_grid, I_param=I_param,
        state_rates=state_rates, I_eff=I_eff,
        # parametric rate function (true workload states)
        P_true=P_true, theta_grid_oracle=oracle_theta_grid,
        lam_oracle=lam_oracle, I_oracle=I_oracle,
        oracle_state_rates=oracle_state_rates, I_eff_oracle=I_eff_oracle,
        # non-parametric
        np_theta_grid=np_theta_grid, lam_nonparam=lam_nonparam,
        I_nonparam=I_nonparam, band_lo=band_lo, band_hi=band_hi,
        # tails
        log_tail_emp=log_tail,
        # time series
        ts_latency=ts_latency, ts_states=ts_states,
    )

    print(f"[{name}] saved {out_dir / (name + '_derived.npz')}")
    return {"sla_rows": sla_rows, "name": name}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data", type=Path)
    ap.add_argument("--out", default=None, type=Path)
    ap.add_argument("--allocators", nargs="*", default=ALLOCATORS)
    args = ap.parse_args()

    out_dir = args.out or (args.data / "derived")
    out_dir.mkdir(parents=True, exist_ok=True)

    sla_rows = []
    for name in args.allocators:
        res = analyse_one(name, args.data, out_dir)
        sla_rows.extend(res.get("sla_rows", []))

    if sla_rows:
        sla_df = pd.DataFrame(sla_rows)
        sla_path = out_dir / "sla_table.csv"
        sla_df.to_csv(sla_path, index=False)
        print(f"\nSLA table -> {sla_path}")
        print(sla_df.to_string(index=False))


if __name__ == "__main__":
    main()
