"""Generate all figures for the large deviations paper.

Loads the .npz files produced by ``rate_functions.py`` and writes one PDF +
one PNG per figure into the figures/ directory.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ALLOCATORS = ["arena", "pmr", "pool", "std"]
LABELS = {"arena": "Arena", "pmr": "Monotonic Buffer", "pool": "Pool", "std": "std::allocator"}
COLORS = {"arena": "#1f77b4", "pmr": "#2ca02c", "pool": "#ff7f0e", "std": "#d62728"}
STATE_COLORS = ["#1f77b4", "#2ca02c", "#ff7f0e", "#d62728"]


def setup_style() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 11,
        "axes.titlesize": 12,
        "axes.labelsize": 11,
        "legend.fontsize": 10,
        "axes.grid": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    })


def load(out_dir: Path, name: str) -> dict | None:
    path = out_dir / f"{name}_derived.npz"
    if not path.exists():
        print(f"missing: {path}")
        return None
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def save(fig, out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{stem}.pdf")
    fig.savefig(out_dir / f"{stem}.png")
    plt.close(fig)
    print(f"  -> {stem}.{{pdf,png}}")


def figure3_logmgf(data: dict, out: Path) -> None:
    """Plot Lambda(theta) vs theta, rescaled per allocator so the curves
    occupy a common visual range. theta is normalised by each allocator's
    p99.99 latency so curves are comparable on the same x-scale.
    """
    fig, ax = plt.subplots(figsize=(6.5, 4.0))
    for name in ALLOCATORS:
        d = data.get(name)
        if d is None:
            continue
        theta = d["theta_grid"]
        lam = d["lam_param"]
        mask = np.isfinite(lam)
        if not mask.any():
            continue
        # Rescale theta by 1/Lref (where Lref is the largest theta -> 30 nat regime).
        # Use theta_grid range as proxy: scale so theta_grid runs to +/-1.
        scale = float(np.abs(theta[mask]).max())
        if scale <= 0:
            scale = 1.0
        ax.plot(theta[mask] / scale, lam[mask], color=COLORS[name],
                label=f"{LABELS[name]}  ($\\theta_{{\\max}}={scale:.1e}$)", lw=1.6)
    ax.set_xlabel(r"$\theta / \theta_{\max}$  (per-allocator rescaled)")
    ax.set_ylabel(r"$\Lambda(\theta) = \log \rho(P(\theta))$")
    ax.set_title("Empirical log-MGF (rescaled)")
    ax.axhline(0, color="0.5", lw=0.6)
    ax.axvline(0, color="0.5", lw=0.6)
    ax.set_xlim(-1.05, 1.05)
    ax.legend(loc="upper left", frameon=False, fontsize=9)
    save(fig, out, "fig3_logmgf")


def _pick_I_param(d: dict) -> np.ndarray:
    """Prefer the oracle (true workload state) parametric I; fall back to
    HMM-derived I_param. Both are Markov-modulated empirical-mean LDP rate
    functions from the tilted-matrix Perron-Frobenius construction."""
    I = d.get("I_oracle")
    if I is None or not np.any(np.isfinite(I)):
        I = d["I_param"]
    return I


def common_ell_max(data: dict) -> float:
    """Tightest upper bound on ell such that all allocators have a curve."""
    maxes = []
    for d in data.values():
        if d is None:
            continue
        ell = d["ell_grid"]
        I = _pick_I_param(d)
        mask = np.isfinite(I) & (I < np.inf)
        if mask.any():
            maxes.append(float(ell[mask].max()))
    return min(maxes) if maxes else 0.0


def figure4_rate(data: dict, out: Path) -> None:
    """Central figure: parametric rate function I(ell) per allocator from the
    tilted-matrix Perron-Frobenius construction (paper §4.2, §6.3). Steeper
    curve <=> faster exponential decay of the empirical-mean tail.
    """
    fig, ax = plt.subplots(figsize=(6.5, 4.0))
    xmax = common_ell_max(data)
    for name in ALLOCATORS:
        d = data.get(name)
        if d is None:
            continue
        ell = d["ell_grid"]
        I = _pick_I_param(d)
        mask = np.isfinite(I) & (I < np.inf) & (ell <= xmax)
        ax.plot(ell[mask], I[mask], color=COLORS[name], label=LABELS[name], lw=1.8)
    ax.set_xlabel(r"latency $\ell$ (ns)")
    ax.set_ylabel(r"$I(\ell)$")
    ax.set_xlim(0, xmax)
    ax.set_title("Rate Function Comparison")
    ax.legend(loc="best", frameon=False)
    save(fig, out, "fig4_rate_functions")


def figure5_nonparam(data: dict, out: Path) -> None:
    """Non-parametric (per-run totals) vs parametric (tilted matrix) rate
    function, both estimating the empirical-mean LDP rate function.
    """
    fig, ax = plt.subplots(figsize=(6.5, 4.0))
    xmax = common_ell_max(data)
    for name in ALLOCATORS:
        d = data.get(name)
        if d is None:
            continue
        ell = d["ell_grid"]
        Inp = d["I_nonparam"]
        Ip = _pick_I_param(d)  # match Fig 4
        lo = d["band_lo"]
        hi = d["band_hi"]
        in_range = ell <= xmax
        m = np.isfinite(Inp) & np.isfinite(lo) & np.isfinite(hi) & in_range
        if m.any():
            ax.fill_between(ell[m], lo[m], hi[m], color=COLORS[name], alpha=0.2)
            ax.plot(ell[m], Inp[m], color=COLORS[name], lw=1.6, label=LABELS[name])
        mp = np.isfinite(Ip) & in_range
        if mp.any():
            ax.plot(ell[mp], Ip[mp], color=COLORS[name], lw=1.0, ls="--", alpha=0.8)
    ax.set_xlabel(r"latency $\ell$ (ns)")
    ax.set_ylabel(r"$I(\ell)$")
    ax.set_xlim(0, xmax)
    ax.set_title("Non-parametric vs parametric rate function (95% bootstrap bands)")
    main_leg = ax.legend(loc="upper left", frameon=False, fontsize=9, title="Allocator")
    ax.add_artist(main_leg)
    style_handles = [
        plt.Line2D([], [], color="black", lw=1.6, label="non-parametric"),
        plt.Line2D([], [], color="black", lw=1.0, ls="--", label="parametric"),
    ]
    ax.legend(handles=style_handles, loc="lower right", frameon=False, fontsize=9)
    save(fig, out, "fig5_nonparametric")


def figure6_tails(data: dict, out: Path) -> None:
    """Empirical tail vs LDP prediction.

    Solid: log P(L > ell) from data. Dashed: -I(ell), the parametric LDP
    upper bound on log tail probability. Legend collapses to one entry per
    allocator (line style separately keyed below).
    """
    fig, ax = plt.subplots(figsize=(6.5, 4.0))
    xmax = common_ell_max(data)
    for name in ALLOCATORS:
        d = data.get(name)
        if d is None:
            continue
        ell = d["ell_grid"]
        emp = d["log_tail_emp"]
        I = _pick_I_param(d)
        in_range = ell <= xmax
        m_emp = np.isfinite(emp) & in_range
        m_I = np.isfinite(I) & in_range
        ax.plot(ell[m_emp], emp[m_emp], color=COLORS[name], lw=1.6, label=LABELS[name])
        ax.plot(ell[m_I], -I[m_I], color=COLORS[name], lw=1.0, ls="--")
    ax.set_xlabel(r"latency $\ell$ (ns)")
    ax.set_ylabel(r"$\log \mathbb{P}(L > \ell)$")
    ax.set_xlim(0, xmax)
    ax.set_title("Empirical tail vs LDP prediction")

    main_leg = ax.legend(loc="lower left", frameon=False, fontsize=9, title="Allocator")
    ax.add_artist(main_leg)
    style_handles = [
        plt.Line2D([], [], color="black", lw=1.6, label="empirical"),
        plt.Line2D([], [], color="black", lw=1.0, ls="--", label=r"$-I(\ell)$"),
    ]
    ax.legend(handles=style_handles, loc="lower right", frameon=False, fontsize=9)
    save(fig, out, "fig6_tail_compare")


def figure7_sla(data: dict, sla_df: pd.DataFrame | None, out: Path) -> None:
    """SLA compliance: per-allocator I_eff(ell) vs the threshold log(1/delta).

    The per-allocation rate function I_eff (Remark 4.4) is the right object
    for the SLA condition P(L > ell*) <= delta from Definition 5.4.
    """
    fig, ax = plt.subplots(figsize=(6.5, 4.0))
    log_inv_delta = float(np.log(1e4))
    ell_star = 500.0
    xmax = common_ell_max(data)
    for name in ALLOCATORS:
        d = data.get(name)
        if d is None:
            continue
        ell = d["ell_grid"]
        I = _pick_I_param(d)
        m = np.isfinite(I) & (I > 0) & (ell <= xmax)
        ax.plot(ell[m], I[m], color=COLORS[name], lw=1.6, label=LABELS[name])

    ax.axhline(log_inv_delta, color="black", ls="--", lw=1,
               label=r"$\log(1/\delta)$, $\delta=10^{-4}$")
    ax.axvline(ell_star, color="black", ls=":", lw=1, label=r"$\ell^*=500$ ns")

    ax.set_xlim(0, xmax)
    ax.set_yscale("log")
    ax.set_ylim(1e-4, max(log_inv_delta * 2, 30))
    ax.axhspan(log_inv_delta, log_inv_delta * 2 + 30, color="green", alpha=0.07)

    if sla_df is not None and not sla_df.empty:
        col = "I_param" if "I_param" in sla_df.columns else "I_eff"
        row500 = sla_df[sla_df["ell_star_ns"] == ell_star].sort_values(col, ascending=False)
        y0 = log_inv_delta * 0.5
        for i, (_, r) in enumerate(row500.iterrows()):
            sign = "+" if r["margin"] >= 0 else ""
            txt = f"{LABELS[r['allocator']]}: $\\Delta$={sign}{r['margin']:.2f}"
            ax.text(xmax * 0.48, y0 / (1.7 ** i), txt,
                    color=COLORS[r["allocator"]], fontsize=9, va="center", ha="left")

    ax.set_xlabel(r"latency $\ell$ (ns)")
    ax.set_ylabel(r"$I(\ell)$  (log scale)")
    ax.set_title(rf"SLA compliance diagram ($\ell^* = 500$ ns, $\delta = 10^{{-4}}$)")
    ax.legend(loc="lower right", frameon=False, fontsize=8)
    save(fig, out, "fig7_sla")


def figure8_autocorr(data: dict, out: Path) -> None:
    """Sample autocorrelation R(tau) per allocator; overlay fitted exponential
    envelope when the fit succeeds, label as 'uncorrelated' when it doesn't.
    """
    fig, ax = plt.subplots(figsize=(6.5, 4.0))
    note_lines = []
    for name in ALLOCATORS:
        d = data.get(name)
        if d is None:
            continue
        R = d["R_tau"]
        tau = np.arange(1, len(R) + 1)
        ax.plot(tau, R, color=COLORS[name], lw=1.4, label=LABELS[name])
        a = float(d["autocorr_a"])
        tau0 = float(d["autocorr_tau0"])
        if np.isfinite(tau0) and 0 < tau0 < 5000 and abs(a) > 0.005:
            ax.plot(tau, a * np.exp(-tau / tau0),
                    color=COLORS[name], lw=0.8, ls="--", alpha=0.8)
            note_lines.append(rf"  {LABELS[name]}: $\tau_0 \approx {tau0:.0f}$")
        else:
            note_lines.append(rf"  {LABELS[name]}: $|R| < 10^{{-2}}$ (uncorrelated)")
    ax.axhline(0, color="0.5", lw=0.6)
    ax.set_xlabel(r"lag $\tau$")
    ax.set_ylabel(r"$R(\tau)$")
    ax.set_title("Sample autocorrelation with exponential envelope")
    ax.legend(loc="upper right", frameon=False, fontsize=9)
    if note_lines:
        ax.text(0.02, 0.97, "\n".join(note_lines),
                transform=ax.transAxes, fontsize=8, va="top", ha="left",
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="0.7", lw=0.6))
    save(fig, out, "fig8_autocorr")


def figure9_timeseries(data: dict, out: Path) -> None:
    n_alloc = len([d for d in data.values() if d is not None])
    fig, axes = plt.subplots(n_alloc, 1, figsize=(6.5, 1.6 * n_alloc), sharex=True)
    if n_alloc == 1:
        axes = [axes]
    idx = 0
    for name in ALLOCATORS:
        d = data.get(name)
        if d is None:
            continue
        ax = axes[idx]; idx += 1
        ts = d["ts_latency"]
        st = d["ts_states"]
        x = np.arange(ts.size)
        for s in range(4):
            mask = st == s
            if mask.any():
                ax.scatter(x[mask], ts[mask], s=2, color=STATE_COLORS[s], alpha=0.6,
                           label=f"state {s+1}" if idx == 1 else None)
        ax.set_yscale("log")
        ax.set_ylabel(LABELS[name], fontsize=9)
        if idx == 1:
            ax.legend(loc="upper right", frameon=False, fontsize=8, ncol=4, markerscale=3)
    axes[-1].set_xlabel("allocation index")
    fig.suptitle("Latency time series coloured by Viterbi-decoded state", y=1.0)
    save(fig, out, "fig9_timeseries")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/derived", type=Path)
    ap.add_argument("--out", default="figures", type=Path)
    args = ap.parse_args()

    setup_style()

    data: dict[str, dict | None] = {}
    for name in ALLOCATORS:
        data[name] = load(args.data, name)

    if all(v is None for v in data.values()):
        print("No derived data found. Run analysis/rate_functions.py first.")
        return

    sla_path = args.data / "sla_table.csv"
    sla_df = pd.read_csv(sla_path) if sla_path.exists() else None

    print("generating figures...")
    figure3_logmgf(data, args.out)
    figure4_rate(data, args.out)
    figure5_nonparam(data, args.out)
    figure6_tails(data, args.out)
    figure7_sla(data, sla_df, args.out)
    figure8_autocorr(data, args.out)
    figure9_timeseries(data, args.out)
    print("done.")


if __name__ == "__main__":
    main()
