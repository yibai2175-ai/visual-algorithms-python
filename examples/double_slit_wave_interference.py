#!/usr/bin/env python3
"""
Yibai Studio — Free Visual Algorithms Teaser (MIT License)
Double-Slit Wave Interference: 2D Coherent Field & Detector Intensity (V = 1.0 vs. V = 0.25)

Pure Python + NumPy + Matplotlib (ZERO SciPy / ZERO LaTeX / TeXLive required).
Saves a crisp 1920x1080 Dark Cinema preview PNG by default.

Usage:
    python3 -W error::RuntimeWarning examples/double_slit_wave_interference.py
    python3 -W error::RuntimeWarning examples/double_slit_wave_interference.py --output custom.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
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
# Pure-NumPy Huygens–Fresnel Coherent Wave Simulation
# ---------------------------------------------------------------------------
def slit_field_2d(
    x_grid: np.ndarray,
    y_grid: np.ndarray,
    y_center: float,
    slit_width: float,
    wavelength: float,
    n_sub: int = 13,
) -> np.ndarray:
    """Compute complex scalar cylindrical wave field emitted by one slit at x = 0."""
    k = 2.0 * np.pi / wavelength
    offsets = np.linspace(-0.5 * slit_width, 0.5 * slit_width, n_sub)
    field = np.zeros_like(x_grid, dtype=np.complex128)
    for dy in offsets:
        r = np.hypot(x_grid, y_grid - (y_center + dy))
        r_safe = np.maximum(r, 0.28)
        field += np.exp(1j * k * r_safe) / np.sqrt(r_safe)
    return field / n_sub


def intensity_with_visibility(e1: np.ndarray, e2: np.ndarray, vis: float) -> np.ndarray:
    """Partial-coherence two-slit intensity: |E1|^2 + |E2|^2 + 2 V Re(E1* E2)."""
    i1 = np.abs(e1) ** 2
    i2 = np.abs(e2) ** 2
    cross = 2.0 * np.real(np.conj(e1) * e2)
    return i1 + i2 + vis * cross


def measure_central_visibility(y: np.ndarray, intensity: np.ndarray, half_window: float = 3.0) -> float:
    """Measure Michelson visibility V = (I_max - I_min) / (I_max + I_min) near center."""
    mask = np.abs(y) <= half_window
    sub = intensity[mask]
    i_max = float(sub.max())
    i_min = float(sub.min())
    return (i_max - i_min) / max(i_max + i_min, 1e-16)


def render_preview(output_path: Path) -> dict[str, float]:
    """Compute 2D Huygens field + detector curves and save 1920x1080 Dark Cinema PNG."""
    configure_style()

    # Physical optical parameters (micrometers)
    wavelength = 0.55     # 550 nm green-cyan
    slit_sep = 4.0        # center-to-center d = 4.0 um
    slit_width = 1.0      # slit opening a = 1.0 um
    screen_l = 20.0       # detector plane L = 20.0 um

    # 2D wavefield domain
    nx, ny = 420, 340
    xs = np.linspace(0.15, screen_l, nx)
    ys = np.linspace(-11.5, 11.5, ny)
    XX, YY = np.meshgrid(xs, ys)

    e1_2d = slit_field_2d(XX, YY, +0.5 * slit_sep, slit_width, wavelength, n_sub=11)
    e2_2d = slit_field_2d(XX, YY, -0.5 * slit_sep, slit_width, wavelength, n_sub=11)
    e_tot_2d = e1_2d + e2_2d
    wave_re = np.real(e_tot_2d)

    # Mild radial gain compensation for crisp near- and far-field wavefront readability
    wave_disp = wave_re * np.sqrt(np.maximum(XX, 0.8))
    vmax = float(np.percentile(np.abs(wave_disp), 98.5))
    wave_disp = np.clip(wave_disp / vmax, -1.0, 1.0)

    # High-resolution 1D detector slice at x = screen_l
    y_det = np.linspace(-11.5, 11.5, 900)
    x_det = np.full_like(y_det, screen_l)
    e1_det = slit_field_2d(x_det, y_det, +0.5 * slit_sep, slit_width, wavelength, n_sub=21)
    e2_det = slit_field_2d(x_det, y_det, -0.5 * slit_sep, slit_width, wavelength, n_sub=21)

    i_v100 = intensity_with_visibility(e1_det, e2_det, 1.00)
    i_v025 = intensity_with_visibility(e1_det, e2_det, 0.25)
    i_v000 = intensity_with_visibility(e1_det, e2_det, 0.00)

    norm = float(i_v100.max())
    i_v100 /= norm
    i_v025 /= norm
    i_v000 /= norm

    v_meas_100 = measure_central_visibility(y_det, i_v100, half_window=2.2)
    v_meas_025 = measure_central_visibility(y_det, i_v025, half_window=2.2)
    fringe_dy = wavelength * screen_l / slit_sep

    # --- Figure & Layout (1920x1080 exact) ---
    fig = plt.figure(figsize=(16, 9), dpi=120, facecolor=BG_FIG)
    gs = gridspec.GridSpec(
        2, 2,
        width_ratios=[1.22, 1.0],
        height_ratios=[1.25, 0.72],
        left=0.055, right=0.968,
        top=0.840, bottom=0.105,
        wspace=0.21, hspace=0.38,
    )
    ax_field = fig.add_subplot(gs[:, 0])
    ax_int = fig.add_subplot(gs[0, 1])
    ax_band = fig.add_subplot(gs[1, 1])

    # --- Header Banner ---
    fig.text(
        0.055, 0.940,
        "Double-Slit Wave Interference  —  2D Field & Visibility (V = 1.0 vs. 0.25)",
        fontsize=18.4, fontweight="bold", color=TEXT_MAIN,
    )
    fig.text(
        0.055, 0.898,
        rf"Huygens–Fresnel superposition   |   $\lambda = 550\,\mathrm{{nm}}$, $d = 4.0\,\mu\mathrm{{m}}$, "
        rf"$a = 1.0\,\mu\mathrm{{m}}$, $L = 20.0\,\mu\mathrm{{m}}$, fringe pitch $\Delta y \approx \lambda L/d = {fringe_dy:.2f}\,\mu\mathrm{{m}}$",
        fontsize=11.4, color=TEXT_MUTED,
    )
    fig.text(
        0.968, 0.942,
        "PURE NUMPY  •  ZERO SCIPY",
        fontsize=9.6, fontweight="bold", color=EMERALD, ha="right",
        bbox=dict(boxstyle="round,pad=0.34", facecolor="#07221B", edgecolor=EMERALD, lw=0.9),
    )

    # --- Panel 1: 2D Coherent Wave Field Heatmap ---
    cmap_wave = LinearSegmentedColormap.from_list(
        "yibai_wave",
        ["#1A0B2E", "#4C1D95", "#0B132B", "#0EA5E9", "#E0F2FE"],
    )
    im = ax_field.imshow(
        wave_disp,
        extent=[0.15, screen_l, ys[0], ys[-1]],
        origin="lower",
        aspect="auto",
        cmap=cmap_wave,
        vmin=-1.0,
        vmax=1.0,
        interpolation="bilinear",
    )

    # Physical barrier wall at x = 0 with two open slits
    wall_x0 = -0.95
    wall_w = 1.12
    slit_top = 0.5 * slit_sep
    y_bot_edge = ys[0]
    y_top_edge = ys[-1]
    segments = [
        (y_bot_edge, -slit_top - 0.5 * slit_width),
        (-slit_top + 0.5 * slit_width, slit_top - 0.5 * slit_width),
        (slit_top + 0.5 * slit_width, y_top_edge),
    ]
    for y0, y1 in segments:
        ax_field.add_patch(
            Rectangle((wall_x0, y0), wall_w, y1 - y0, facecolor="#1E293B", edgecolor="#64748B", lw=0.9, zorder=5)
        )
    # Highlight slit openings
    for yc in (-slit_top, slit_top):
        ax_field.plot([0.08, 0.08], [yc - 0.5 * slit_width, yc + 0.5 * slit_width],
                      color=EMERALD, linewidth=3.0, zorder=6)

    # Subtle nodal / constructive angle guide lines (m = 0, ±1, ±2)
    for m_ord in (-2, -1, 0, 1, 2):
        sin_th = m_ord * wavelength / slit_sep
        if abs(sin_th) < 0.85:
            tan_th = sin_th / np.sqrt(1.0 - sin_th * sin_th)
            x_ray = np.array([0.15, screen_l])
            y_ray = x_ray * tan_th
            ax_field.plot(
                x_ray, y_ray, color=AMBER if m_ord == 0 else "#CBD5E1",
                linestyle="--", linewidth=0.95 if m_ord == 0 else 0.65,
                alpha=0.55 if m_ord == 0 else 0.30, zorder=4,
            )

    # Detector plane line
    ax_field.axvline(screen_l - 0.06, color=AMBER, linestyle="-", linewidth=2.2, alpha=0.9, zorder=6)
    ax_field.text(
        screen_l - 0.55, 10.6, "Detector\nscreen",
        color=AMBER, fontsize=8.8, fontweight="bold", ha="right", va="top",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#081020", edgecolor=AMBER, lw=0.7, alpha=0.88),
        zorder=7,
    )

    cbar = fig.colorbar(im, ax=ax_field, pad=0.022, fraction=0.042)
    cbar.ax.tick_params(labelsize=8.4, colors=TEXT_MUTED)
    cbar.outline.set_edgecolor(SPINE_COL)
    cbar.set_label(r"Normalized wave amplitude  $\mathrm{Re}[E(x,y)]$", fontsize=9.8, color=TEXT_MAIN)

    ax_field.set_xlim(-1.05, screen_l)
    ax_field.set_ylim(-11.5, 11.5)
    ax_field.set_title(
        r"2D Coherent Scalar Wavefield  $\mathrm{Re}[E_1(x,y) + E_2(x,y)]$",
        fontsize=13.0, fontweight="bold", pad=10,
    )
    ax_field.set_xlabel(r"Propagation distance  $x$  ($\mu$m)", fontsize=10.8)
    ax_field.set_ylabel(r"Transverse coordinate  $y$  ($\mu$m)", fontsize=10.8)

    # --- Panel 2: Detector Intensity I(y) ---
    ax_int.fill_between(y_det, 0.0, i_v100, color=CYAN, alpha=0.14, zorder=1)
    ax_int.plot(y_det, i_v100, color=CYAN, linewidth=2.2, zorder=4,
                label=rf"Coherent  $V = 1.00$  (meas. ${v_meas_100:.2f}$)")
    ax_int.plot(y_det, i_v025, color=AMBER, linewidth=2.0, zorder=3,
                label=rf"Partial  $V = 0.25$  (meas. ${v_meas_025:.2f}$)")
    ax_int.plot(y_det, i_v000, color=TEXT_MUTED, linewidth=1.3, linestyle="--", zorder=2,
                label=r"Incoherent envelope  $V = 0.00$")

    # Annotate fringe pitch Δy between m=-1 max and central max (left side, clear of legend)
    ax_int.annotate(
        "", xy=(0.0, 0.87), xytext=(-fringe_dy, 0.87),
        arrowprops=dict(arrowstyle="<->", color=EMERALD, lw=1.45),
        zorder=6,
    )
    ax_int.text(
        -0.5 * fringe_dy - 0.85, 0.96,
        rf"$\Delta y \approx {fringe_dy:.2f}\,\mu\mathrm{{m}}$",
        color=EMERALD, fontsize=8.7, ha="center", va="bottom", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.18", facecolor="#081020", edgecolor=EMERALD, lw=0.65, alpha=0.90),
        zorder=7,
    )

    ax_int.set_xlim(-11.5, 11.5)
    ax_int.set_ylim(-0.02, 1.18)
    ax_int.set_title(
        r"Detector Screen Intensity  $I(y)$  at $x = 20\,\mu\mathrm{m}$",
        fontsize=12.6, fontweight="bold", pad=9,
    )
    ax_int.set_xlabel(r"Screen position  $y$  ($\mu$m)", fontsize=10.6)
    ax_int.set_ylabel(r"Normalized intensity  $I / I_{\max}$", fontsize=10.6)
    ax_int.grid(True, alpha=0.45)
    ax_int.legend(
        loc="upper right", fontsize=8.6, frameon=True,
        facecolor="#0F172A", edgecolor=SPINE_COL, framealpha=0.92,
    )

    # --- Panel 3: Simulated Photographic Detector Fringe Bands ---
    cmap_cyan = LinearSegmentedColormap.from_list("det_cyan", ["#050814", "#0284C7", "#E0F2FE"])
    cmap_amber = LinearSegmentedColormap.from_list("det_amber", ["#050814", "#D97706", "#FEF3C7"])

    # Stack normalized 1D profiles into RGB bands directly for crisp side-by-side comparison
    rgb_v100 = cmap_cyan(np.tile(i_v100[None, :], (40, 1)))[:, :, :3]
    rgb_sep = np.full((12, len(y_det), 3), matplotlib.colors.to_rgb(BG_AX))
    rgb_v025 = cmap_amber(np.tile(i_v025[None, :], (40, 1)))[:, :, :3]
    stacked = np.concatenate([rgb_v025, rgb_sep, rgb_v100], axis=0)

    ax_band.imshow(stacked, extent=[-11.5, 11.5, 0.0, 1.0], origin="lower", aspect="auto")
    ax_band.text(
        -11.0, 0.785,
        r"$V = 1.00$  (Full quantum interference)",
        color=TEXT_MAIN, fontsize=9.1, fontweight="bold", va="center",
        bbox=dict(boxstyle="round,pad=0.20", facecolor="#050814", edgecolor=CYAN, lw=0.75, alpha=0.84),
    )
    ax_band.text(
        -11.0, 0.215,
        r"$V = 0.25$  (75% which-way decoherence)",
        color=TEXT_MAIN, fontsize=9.1, fontweight="bold", va="center",
        bbox=dict(boxstyle="round,pad=0.20", facecolor="#050814", edgecolor=AMBER, lw=0.75, alpha=0.84),
    )
    ax_band.set_yticks([])
    ax_band.set_xlim(-11.5, 11.5)
    ax_band.set_title(
        r"Simulated Detector Fringe Bands  ($V = 1.00$ vs. $V = 0.25$)",
        fontsize=12.4, fontweight="bold", pad=8,
    )
    ax_band.set_xlabel(r"Screen position  $y$  ($\mu$m)", fontsize=10.6)

    # --- Footer Strip ---
    fig.text(
        0.055, 0.030,
        "Live 24-Model Lab v6.5: /lab?model=wave_interference   |   All-Access Bundle v5.0 (BUNDLE45): yibai4.gumroad.com/l/hrtmnw",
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
        "fringe_dy_um": fringe_dy,
        "v_meas_100": v_meas_100,
        "v_meas_025": v_meas_025,
        "i_center_100": float(i_v100[len(y_det) // 2]),
        "i_center_025": float(i_v025[len(y_det) // 2]),
    }


def main() -> None:
    default_out = (
        Path(__file__).resolve().parent.parent / "previews" / "double_slit_wave_interference_1920x1080.png"
    )
    parser = argparse.ArgumentParser(description="Render 1920x1080 Double-Slit Wave Interference teaser PNG.")
    parser.add_argument("--output", type=Path, default=default_out, help="Output PNG path.")
    args = parser.parse_args()

    m = render_preview(args.output)
    print(
        f"Saved Double-Slit preview -> {args.output} | "
        f"fringe_dy={m['fringe_dy_um']:.3f} um | "
        f"V_meas(1.0)={m['v_meas_100']:.3f} | "
        f"V_meas(0.25)={m['v_meas_025']:.3f} | "
        f"I0(1.0)={m['i_center_100']:.3f} | "
        f"I0(0.25)={m['i_center_025']:.3f}"
    )


if __name__ == "__main__":
    main()
