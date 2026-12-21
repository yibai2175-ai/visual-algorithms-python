#!/usr/bin/env python3
"""
Yibai Studio — Free Visual Algorithms Teaser (MIT License)
Fourier Epicycles & Complex DFT: N = 1, 4, 12, 32 Reconstruction + Spectrum

Pure Python + NumPy + Matplotlib (ZERO SciPy / ZERO LaTeX / TeXLive required).
Saves a crisp 1920x1080 Dark Cinema preview PNG by default.

Usage:
    python3 -W error::RuntimeWarning examples/fourier_epicycles_dft.py
    python3 -W error::RuntimeWarning examples/fourier_epicycles_dft.py --output custom.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np


# ---------------------------------------------------------------------------
# Color Palette (Yibai Studio Dark Cinema Theme)
# ---------------------------------------------------------------------------
BG_FIG = "#050814"
BG_AX = "#0A1122"
GRID_COL = "#1E293B"
SPINE_COL = "#334155"
TEXT_MAIN = "#F8FAFC"
TEXT_MUTED = "#94A3B8"
CYAN = "#38BDF8"
VIOLET = "#A78BFA"
AMBER = "#FBBF24"
CORAL = "#FB7185"
EMERALD = "#34D399"


def configure_style() -> None:
    """Configure crisp TeX-free Computer Modern math typography."""
    plt.rcParams.update({
        "text.usetex": False,
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "mathtext.fontset": "cm",
        "figure.facecolor": BG_FIG,
        "axes.facecolor": BG_AX,
        "axes.edgecolor": SPINE_COL,
        "axes.linewidth": 1.0,
        "axes.labelcolor": TEXT_MAIN,
        "xtick.color": TEXT_MUTED,
        "ytick.color": TEXT_MUTED,
        "text.color": TEXT_MAIN,
        "grid.color": GRID_COL,
        "grid.linestyle": "--",
        "grid.linewidth": 0.65,
        "savefig.facecolor": BG_FIG,
        "savefig.edgecolor": "none",
    })


# ---------------------------------------------------------------------------
# Pure-NumPy Complex DFT & Epicycle Reconstruction
# ---------------------------------------------------------------------------
def build_star_contour(m: int = 256) -> np.ndarray:
    """Construct a crisp closed 5-pointed star polygon as complex samples z[n]."""
    n_points = 5
    r_outer = 1.00
    r_inner = 0.42
    vertices = []
    for i in range(2 * n_points):
        angle = np.pi / 2.0 + i * np.pi / n_points
        rad = r_outer if i % 2 == 0 else r_inner
        vertices.append(complex(rad * np.cos(angle), rad * np.sin(angle)))
    vertices.append(vertices[0])
    verts = np.array(vertices, dtype=np.complex128)

    # Uniform arc-length resampling along perimeter
    seg_lens = np.abs(np.diff(verts))
    cum_len = np.concatenate([[0.0], np.cumsum(seg_lens)])
    total_len = float(cum_len[-1])
    sample_s = np.linspace(0.0, total_len, m, endpoint=False)

    z = np.empty(m, dtype=np.complex128)
    for idx, s in enumerate(sample_s):
        seg_i = int(np.searchsorted(cum_len, s, side="right")) - 1
        seg_i = min(seg_i, len(seg_lens) - 1)
        alpha = (s - cum_len[seg_i]) / seg_lens[seg_i]
        z[idx] = (1.0 - alpha) * verts[seg_i] + alpha * verts[seg_i + 1]
    return z


def compute_complex_dft(z: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Compute exact centered complex DFT coefficients c_k and Parseval error."""
    m = len(z)
    c_raw = np.fft.fft(z) / m
    freqs_raw = np.fft.fftfreq(m, d=1.0 / m).astype(int)

    # Verify Parseval theorem: (1/M) sum |z[n]|^2 == sum |c_k|^2
    energy_time = float(np.mean(np.abs(z) ** 2))
    energy_freq = float(np.sum(np.abs(c_raw) ** 2))
    parseval_err = abs(energy_time - energy_freq) / max(energy_time, 1e-16)
    return freqs_raw, c_raw, parseval_err


def reconstruct_top_n(
    freqs: np.ndarray,
    coeffs: np.ndarray,
    order_desc: np.ndarray,
    n_modes: int,
    t_grid: np.ndarray,
) -> np.ndarray:
    """Reconstruct closed curve using top-N dominant complex harmonic modes."""
    sel = order_desc[:n_modes]
    k_sel = freqs[sel][:, None]        # (N, 1)
    c_sel = coeffs[sel][:, None]       # (N, 1)
    phase = 2.0 * np.pi * k_sel * t_grid[None, :]
    return np.sum(c_sel * np.exp(1j * phase), axis=0)


def epicycle_chain(
    freqs: np.ndarray,
    coeffs: np.ndarray,
    order_desc: np.ndarray,
    n_modes: int,
    t_val: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return complex centers and radii for the chained epicycles at phase t_val."""
    sel = order_desc[:n_modes]
    k_sel = freqs[sel]
    c_sel = coeffs[sel]
    vectors = c_sel * np.exp(1j * 2.0 * np.pi * k_sel * t_val)
    radii = np.abs(vectors)
    centers = np.concatenate([[0.0 + 0.0j], np.cumsum(vectors)])
    return centers, radii


def render_preview(output_path: Path, m_samples: int = 256) -> dict[str, float]:
    """Compute DFT, render 1920x1080 Dark Cinema multi-panel PNG, and return metrics."""
    configure_style()

    z_target = build_star_contour(m=m_samples)
    freqs, coeffs, parseval_err = compute_complex_dft(z_target)
    mags = np.abs(coeffs)
    order_desc = np.argsort(-mags)
    total_energy = float(np.sum(mags ** 2))

    t_samples = np.linspace(0.0, 1.0, m_samples, endpoint=False)
    t_dense = np.linspace(0.0, 1.0, 720, endpoint=True)
    t_snap = 0.085  # Visually dramatic arm angle on upper-left star lobe

    ns_show = [1, 4, 12, 32]
    panel_colors = [VIOLET, AMBER, CYAN, EMERALD]
    rms_by_n: dict[int, float] = {}
    energy_pct_by_n: dict[int, float] = {}

    for n_val in ns_show:
        z_rec = reconstruct_top_n(freqs, coeffs, order_desc, n_val, t_samples)
        rms_by_n[n_val] = float(np.sqrt(np.mean(np.abs(z_rec - z_target) ** 2)))
        energy_pct_by_n[n_val] = 100.0 * float(np.sum(mags[order_desc[:n_val]] ** 2)) / total_energy

    # Full convergence curves N = 1..64
    n_curve = np.arange(1, 65)
    rms_curve = np.empty_like(n_curve, dtype=np.float64)
    pct_curve = np.empty_like(n_curve, dtype=np.float64)
    for i, nv in enumerate(n_curve):
        zr = reconstruct_top_n(freqs, coeffs, order_desc, int(nv), t_samples)
        rms_curve[i] = float(np.sqrt(np.mean(np.abs(zr - z_target) ** 2)))
        pct_curve[i] = 100.0 * float(np.sum(mags[order_desc[:int(nv)]] ** 2)) / total_energy

    # --- Figure & Layout (1920x1080 exact) ---
    fig = plt.figure(figsize=(16, 9), dpi=120, facecolor=BG_FIG)
    gs_top = gridspec.GridSpec(
        1, 4,
        left=0.042, right=0.968,
        top=0.815, bottom=0.455,
        wspace=0.14,
    )
    gs_bot = gridspec.GridSpec(
        1, 2,
        width_ratios=[1.22, 1.0],
        left=0.055, right=0.955,
        top=0.365, bottom=0.105,
        wspace=0.22,
    )

    # --- Header Banner ---
    fig.text(
        0.042, 0.940,
        "Fourier Epicycles & Complex DFT  —  Reconstruction (N = 1, 4, 12, 32)",
        fontsize=18.8, fontweight="bold", color=TEXT_MAIN,
    )
    fig.text(
        0.042, 0.898,
        rf"Pure-NumPy DFT of a $M={m_samples}$-point closed star contour   |   "
        rf"$z(t) = \sum c_k e^{{i 2\pi k t}}$   |   Parseval residual: ${parseval_err:.2e}$",
        fontsize=11.6, color=TEXT_MUTED,
    )
    fig.text(
        0.968, 0.942,
        "PURE NUMPY  •  ZERO SCIPY",
        fontsize=9.6, fontweight="bold", color=EMERALD, ha="right",
        bbox=dict(boxstyle="round,pad=0.34", facecolor="#07221B", edgecolor=EMERALD, lw=0.9),
    )

    # --- Top Row: 4 Epicycle Reconstruction Panels ---
    theta_c = np.linspace(0.0, 2.0 * np.pi, 180)
    z_target_closed = np.append(z_target, z_target[0])

    for col_i, (n_val, accent) in enumerate(zip(ns_show, panel_colors)):
        ax = fig.add_subplot(gs_top[0, col_i])
        ax.set_aspect("equal", adjustable="box")

        # Ground truth dashed outline
        ax.plot(z_target_closed.real, z_target_closed.imag, color="#475569",
                linestyle="--", linewidth=1.15, alpha=0.80, zorder=1)

        # Reconstructed curve with subtle glow
        z_curve = reconstruct_top_n(freqs, coeffs, order_desc, n_val, t_dense)
        ax.plot(z_curve.real, z_curve.imag, color=accent, linewidth=4.8, alpha=0.16, zorder=2)
        ax.plot(z_curve.real, z_curve.imag, color=accent, linewidth=2.0, alpha=0.96, zorder=3)

        # Chained epicycle circles + phasor arms at t_snap
        centers, radii = epicycle_chain(freqs, coeffs, order_desc, n_val, t_snap)
        for j in range(n_val):
            r = float(radii[j])
            if r >= 0.015:
                cx, cy = centers[j].real, centers[j].imag
                circ_alpha = max(0.14, 0.45 - 0.012 * j)
                ax.plot(cx + r * np.cos(theta_c), cy + r * np.sin(theta_c),
                        color="#94A3B8", linewidth=0.75, alpha=circ_alpha, zorder=2)
            # Phasor vector arm
            ax.plot(
                [centers[j].real, centers[j + 1].real],
                [centers[j].imag, centers[j + 1].imag],
                color=TEXT_MAIN if j < 6 else "#CBD5E1",
                linewidth=1.15 if j < 4 else 0.70,
                alpha=0.88 if j < 6 else 0.55,
                zorder=4,
            )

        tip = centers[-1]
        ax.scatter([tip.real], [tip.imag], s=52, color=CORAL, edgecolor=TEXT_MAIN,
                   linewidth=1.0, zorder=6)

        ax.set_xlim(-1.26, 1.26)
        ax.set_ylim(-1.18, 1.32)
        ax.set_xticks([-1, 0, 1])
        ax.set_yticks([-1, 0, 1])
        ax.tick_params(labelsize=8.4)
        ax.grid(True, alpha=0.35)
        ax.set_title(
            rf"Top $N = {n_val}$ Modes",
            fontsize=13.0, fontweight="bold", pad=8, color=accent,
        )
        ax.text(
            0.5, 0.045,
            f"RMS = {rms_by_n[n_val]:.4f}   |   E = {energy_pct_by_n[n_val]:.2f}%",
            transform=ax.transAxes, fontsize=8.5, ha="center", va="bottom",
            family="monospace", color=TEXT_MAIN,
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#081020", edgecolor=accent, lw=0.75, alpha=0.92),
            zorder=8,
        )

    # --- Bottom-Left: Harmonic Amplitude Spectrum |c_k| ---
    ax_spec = fig.add_subplot(gs_bot[0, 0])
    k_range = 24
    mask_k = np.abs(freqs) <= k_range
    k_plot = freqs[mask_k]
    m_plot = mags[mask_k]
    idx_sort = np.argsort(k_plot)
    k_plot = k_plot[idx_sort]
    m_plot = m_plot[idx_sort]

    top32_set = set(int(freqs[i]) for i in order_desc[:32])
    colors_bar = [CYAN if int(k) in top32_set else "#334155" for k in k_plot]
    ax_spec.bar(k_plot, m_plot, width=0.68, color=colors_bar, edgecolor="none", alpha=0.92, zorder=3)

    # Annotate dominant 5-fold symmetry sidebands k = +1, -4, +6, -9
    peaks = [(1, "+1\nfund."), (-4, "-4"), (6, "+6"), (-9, "-9"), (11, "+11")]
    for kp, lbl in peaks:
        idx_k = int(np.where(k_plot == kp)[0][0])
        val = float(m_plot[idx_k])
        ax_spec.text(
            kp, val + 0.025, lbl, ha="center", va="bottom",
            fontsize=8.2, color=AMBER if abs(kp) <= 6 else TEXT_MUTED, fontweight="bold",
        )

    ax_spec.set_xlim(-k_range - 0.8, k_range + 0.8)
    ax_spec.set_ylim(0.0, float(m_plot.max()) * 1.24)
    ax_spec.set_title(
        r"Complex Harmonic Spectrum  $|c_k|$  (5-fold star sidebands: $k \equiv 1\ (\mathrm{mod}\ 5)$)",
        fontsize=12.4, fontweight="bold", pad=8,
    )
    ax_spec.set_xlabel(r"Harmonic frequency index  $k$", fontsize=10.6)
    ax_spec.set_ylabel(r"Amplitude  $|c_k|$", fontsize=10.6)
    ax_spec.grid(True, axis="y", alpha=0.45)

    # Custom legend patches for spectrum
    from matplotlib.patches import Patch
    ax_spec.legend(
        handles=[
            Patch(facecolor=CYAN, label="Retained in top N = 32"),
            Patch(facecolor="#334155", label="Truncated tail modes"),
        ],
        loc="upper right", fontsize=8.6, frameon=True,
        facecolor="#0F172A", edgecolor=SPINE_COL, framealpha=0.92,
    )

    # --- Bottom-Right: RMS Error & Energy Capture vs N ---
    ax_err = fig.add_subplot(gs_bot[0, 1])
    ax_pct = ax_err.twinx()

    l1, = ax_err.semilogy(n_curve, rms_curve, color=CORAL, linewidth=2.2, label="RMS error", zorder=4)
    l2, = ax_pct.plot(n_curve, pct_curve, color=EMERALD, linewidth=2.0, linestyle="--",
                      label="Energy captured (%)", zorder=3)

    for nv, col in zip(ns_show, panel_colors):
        ax_err.axvline(nv, color=col, linestyle=":", linewidth=1.1, alpha=0.75, zorder=2)
        ax_err.scatter([nv], [rms_by_n[nv]], s=46, color=col, edgecolor=TEXT_MAIN,
                       linewidth=0.9, zorder=6)

    ax_err.set_xlim(0.5, 64.5)
    ax_err.set_ylim(3e-4, 5e-1)
    ax_pct.set_ylim(65.0, 101.2)
    ax_pct.spines["top"].set_color(SPINE_COL)
    ax_pct.spines["right"].set_color(EMERALD)
    ax_pct.spines["left"].set_color(CORAL)
    ax_pct.tick_params(axis="y", colors=EMERALD)
    ax_err.tick_params(axis="y", colors=CORAL)

    ax_err.set_title(
        r"Reconstruction Convergence & Parseval Energy vs. Modes $N$",
        fontsize=12.4, fontweight="bold", pad=8,
    )
    ax_err.set_xlabel(r"Number of retained harmonics  $N$", fontsize=10.6)
    ax_err.set_ylabel(r"RMS error  $\|z_N - z\|_2$", fontsize=10.5, color=CORAL)
    ax_pct.set_ylabel(r"Energy captured  (%)", fontsize=10.5, color=EMERALD)
    ax_err.grid(True, which="major", alpha=0.40)

    ax_err.legend(
        handles=[l1, l2], loc="center right", fontsize=8.8, frameon=True,
        facecolor="#0F172A", edgecolor=SPINE_COL, framealpha=0.92,
    )

    # --- Footer Strip ---
    fig.text(
        0.042, 0.030,
        "Live 16-Model Lab v4.5: /lab?model=fourier_epicycles   |   Pack 03 v2.0 (7 Scenes, ALGO14): yibai4.gumroad.com/l/nvhfdx",
        fontsize=9.4, color=TEXT_MUTED,
    )
    fig.text(
        0.968, 0.030,
        "Yibai Studio  •  github.com/yibai2175-ai/visual-algorithms-python",
        fontsize=9.4, color=CYAN, ha="right",
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=120, facecolor=BG_FIG)
    plt.close(fig)

    return {
        "parseval_err": parseval_err,
        "rms_1": rms_by_n[1],
        "rms_4": rms_by_n[4],
        "rms_12": rms_by_n[12],
        "rms_32": rms_by_n[32],
        "e_pct_32": energy_pct_by_n[32],
    }


def main() -> None:
    default_out = (
        Path(__file__).resolve().parent.parent / "previews" / "fourier_epicycles_dft_1920x1080.png"
    )
    parser = argparse.ArgumentParser(description="Render 1920x1080 Fourier Epicycles DFT teaser PNG.")
    parser.add_argument("--output", type=Path, default=default_out, help="Output PNG path.")
    args = parser.parse_args()

    m = render_preview(args.output)
    print(
        f"Saved Fourier Epicycles DFT preview -> {args.output} | "
        f"parseval_err={m['parseval_err']:.2e} | "
        f"RMS(1,4,12,32)=({m['rms_1']:.4f}, {m['rms_4']:.4f}, {m['rms_12']:.4f}, {m['rms_32']:.4f}) | "
        f"E32={m['e_pct_32']:.2f}%"
    )


if __name__ == "__main__":
    main()
