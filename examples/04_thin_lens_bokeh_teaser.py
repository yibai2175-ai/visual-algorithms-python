#!/usr/bin/env python3
"""
Yibai Studio — Free Visual Algorithms Teaser (MIT License)
04: Physically Based Thin-Lens Optics, 7-Blade Polygonal Bokeh & DoF Curves

Pure Python + NumPy + Matplotlib (ZERO SciPy / ZERO LaTeX / TeXLive required).
Saves a crisp 1920x1080 Dark Cinema preview PNG by default.

Usage:
    python3 examples/04_thin_lens_bokeh_teaser.py
    python3 examples/04_thin_lens_bokeh_teaser.py --output custom.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyBboxPatch, Polygon, Rectangle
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
EMERALD = "#34D399"
AMBER = "#FBBF24"
CORAL = "#FB7185"
VIOLET = "#A78BFA"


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
# Thin-Lens Physics & Pure-NumPy Polygonal Bokeh Synthesizer
# ---------------------------------------------------------------------------
def circle_of_confusion_um(
    z_m: np.ndarray,
    f_mm: float = 85.0,
    s_focus_m: float = 2.5,
    f_number: float = 1.4,
) -> np.ndarray:
    """Exact thin-lens Circle of Confusion diameter in micrometers (um).

    c(z) = [ f^2 / (N * (s_o - f)) ] * |z - s_o| / z
    """
    f_m = f_mm * 1e-3
    coeff_m = (f_m * f_m) / (f_number * (s_focus_m - f_m))
    coc_m = coeff_m * np.abs(z_m - s_focus_m) / z_m
    return coc_m * 1e6


def render_bokeh_plate(
    width: int = 720,
    height: int = 405,
    f_mm: float = 85.0,
    s_focus_m: float = 2.5,
    f_number: float = 1.4,
    n_blades: int = 7,
) -> np.ndarray:
    """Synthesize a depth-layered nocturnal scene with 7-blade aperture bokeh."""
    rng = np.random.default_rng(42)

    # Vertical twilight-to-midnight gradient backdrop
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float64)
    yn = yy / max(1, height - 1)
    xn = xx / max(1, width - 1)
    canvas = np.zeros((height, width, 3), dtype=np.float64)
    canvas[:, :, 0] = 0.015 + 0.032 * (yn**1.5)
    canvas[:, :, 1] = 0.025 + 0.048 * (yn**1.2)
    canvas[:, :, 2] = 0.075 + 0.090 * (1.0 - 0.55 * yn)

    # Subtle horizon glow
    horizon = np.exp(-((yn - 0.64) / 0.16) ** 2) * (0.65 + 0.35 * np.exp(-((xn - 0.52) / 0.42) ** 2))
    canvas[:, :, 0] += 0.08 * horizon
    canvas[:, :, 1] += 0.05 * horizon
    canvas[:, :, 2] += 0.11 * horizon

    palette = [
        (1.00, 0.72, 0.25),  # warm tungsten streetlight
        (0.22, 0.78, 1.00),  # cyan neon sign
        (1.00, 0.36, 0.52),  # magenta/coral brake light
        (0.24, 0.90, 0.64),  # emerald traffic light
        (0.70, 0.56, 1.00),  # violet billboard glow
        (1.00, 0.94, 0.80),  # crisp warm white specular
    ]

    # Far-to-near depth planes with physically scaled CoC radii (pixels)
    lights: list[tuple[float, float, float, float, tuple[float, float, float]]] = []
    # Background out-of-focus bokeh (z in [6, 26] m)
    for _ in range(38):
        z = float(rng.uniform(6.0, 26.0))
        px = float(rng.uniform(28, width - 28))
        py = float(rng.uniform(26, height * 0.76))
        coc_px = float(circle_of_confusion_um(np.array([z]), f_mm, s_focus_m, f_number)[0]) * 0.020
        rad = float(np.clip(coc_px, 6.0, 44.0))
        col = palette[int(rng.integers(0, len(palette)))]
        intensity = float(rng.uniform(0.32, 0.82))
        lights.append((z, px, py, rad, tuple(c * intensity for c in col)))

    # Mid-ground hero focal-plane sparkles (z near 2.5 m -> razor sharp!)
    hero_x = np.linspace(width * 0.28, width * 0.72, 9)
    for idx, px in enumerate(hero_x):
        z = s_focus_m + float(rng.uniform(-0.18, 0.18))
        py = height * (0.61 + 0.045 * np.sin(idx * 0.9))
        coc_px = float(circle_of_confusion_um(np.array([z]), f_mm, s_focus_m, f_number)[0]) * 0.020
        rad = float(np.clip(coc_px, 2.6, 5.5))
        col = (0.98, 0.98, 1.0) if idx % 2 == 0 else (0.30, 0.88, 1.0)
        lights.append((z, float(px), float(py), rad, tuple(c * 1.15 for c in col)))

    # Foreground giant soft bokeh discs (z in [1.05, 1.55] m)
    for _ in range(8):
        z = float(rng.uniform(1.05, 1.55))
        px = float(rng.choice([rng.uniform(20, width * 0.24), rng.uniform(width * 0.76, width - 20)]))
        py = float(rng.uniform(height * 0.18, height * 0.88))
        coc_px = float(circle_of_confusion_um(np.array([z]), f_mm, s_focus_m, f_number)[0]) * 0.017
        rad = float(np.clip(coc_px, 22.0, 56.0))
        col = palette[int(rng.choice([0, 1, 2]))]
        intensity = float(rng.uniform(0.24, 0.44))
        lights.append((z, px, py, rad, tuple(c * intensity for c in col)))

    # Sort back-to-front and splat energy-conserving 7-blade polygonal PSF
    cos_sector = np.cos(np.pi / n_blades)
    for _, px, py, rad, color in sorted(lights, key=lambda item: -item[0]):
        pad = int(np.ceil(rad * 1.35)) + 2
        x0 = max(0, int(np.floor(px - pad)))
        x1 = min(width, int(np.ceil(px + pad)))
        y0 = max(0, int(np.floor(py - pad)))
        y1 = min(height, int(np.ceil(py + pad)))
        if x1 <= x0 or y1 <= y0:
            continue

        lx = (np.arange(x0, x1, dtype=np.float64)[None, :] - px) / rad
        ly = (np.arange(y0, y1, dtype=np.float64)[:, None] - py) / rad
        r_euclid = np.hypot(lx, ly)
        theta = np.arctan2(ly, lx) + 0.22  # subtle iris blade rotation

        # Regular n-gon signed radial distance
        sector = (2.0 * np.pi) / n_blades
        local_ang = np.mod(theta + 0.5 * sector, sector) - 0.5 * sector
        r_poly = r_euclid * np.cos(local_ang) / cos_sector

        # Soft diffraction edge + mild spherical-aberration rim ring
        edge = 1.0 / (1.0 + np.exp((r_poly - 0.96) * 18.0))
        rim_ring = 1.0 + 0.46 * np.exp(-((r_poly - 0.87) / 0.085) ** 2)
        psf = edge * rim_ring

        # Normalize energy modestly so sharp focus stars glow brightly without clipping huge discs
        area_scale = 1.0 / (1.0 + 0.032 * rad)
        weight = psf * area_scale
        canvas[y0:y1, x0:x1, 0] += weight * color[0]
        canvas[y0:y1, x0:x1, 1] += weight * color[1]
        canvas[y0:y1, x0:x1, 2] += weight * color[2]

    # Filmic ACES-inspired tone mapping so highlights roll off cleanly
    img = (canvas * (2.51 * canvas + 0.03)) / (canvas * (2.43 * canvas + 0.59) + 0.14)
    return np.clip(img, 0.0, 1.0)


# ---------------------------------------------------------------------------
# Figure Builder
# ---------------------------------------------------------------------------
def render_preview(output_path: Path) -> None:
    configure_style()
    bokeh_img = render_bokeh_plate()

    # Exact 1920x1080 canvas (16 x 9 inches @ 120 dpi)
    fig = plt.figure(figsize=(16.0, 9.0), dpi=120)
    gs = gridspec.GridSpec(
        2, 2,
        figure=fig,
        width_ratios=[1.22, 1.0],
        height_ratios=[1.06, 1.0],
        wspace=0.18,
        hspace=0.33,
        left=0.052, right=0.968, top=0.835, bottom=0.108,
    )

    ax_ray = fig.add_subplot(gs[:, 0])
    ax_bok = fig.add_subplot(gs[0, 1])
    ax_coc = fig.add_subplot(gs[1, 1])

    # --- Header & Studio Badge ---
    fig.text(
        0.052, 0.940,
        "Physically Based Thin-Lens Optics, 7-Blade Bokeh & Depth of Field",
        fontsize=20.6, fontweight="bold", color=TEXT_MAIN,
    )
    fig.text(
        0.052, 0.892,
        r"$\frac{1}{f} = \frac{1}{s_o} + \frac{1}{s_i},\ \ \ "
        r"c(z) = \frac{f^2}{N(s_o - f)}\,\frac{|z - s_o|}{z}$"
        r"     |     $f = 85\,\mathrm{mm},\ s_o = 2.5\,\mathrm{m},\ 7\text{-blade iris PSF}$",
        fontsize=12.0, color=TEXT_MUTED,
    )
    fig.text(
        0.968, 0.940,
        "YIBAI STUDIO",
        fontsize=11.0, fontweight="bold", color=CYAN, ha="right",
        bbox=dict(boxstyle="round,pad=0.38", facecolor="#0F2942", edgecolor=CYAN, linewidth=1.0),
    )
    fig.text(
        0.968, 0.892,
        "MIT Pure-NumPy Teaser  •  Zero SciPy / TeXLive  •  1920×1080",
        fontsize=9.8, color=TEXT_MUTED, ha="right",
    )

    # --- Panel 1: Thin-Lens Optical Ray-Tracing Diagram ---
    ax_ray.axhline(0.0, color="#475569", linestyle="-.", linewidth=0.95, zorder=1)
    ax_ray.set_xlim(-6.2, 4.1)
    ax_ray.set_ylim(-2.45, 2.45)

    # Key axial positions (schematic coordinates scaled cleanly for readability)
    x_lens = 0.0
    x_sensor = 2.75
    x_focus = -3.15
    x_near = -1.75
    x_far = -5.25
    h_ap = 1.15

    # Draw stylized glass biconvex thin lens
    ts = np.linspace(-1.62, 1.62, 120)
    lens_curve = 0.24 * (1.0 - (ts / 1.62) ** 2)
    poly_pts = np.vstack([
        np.column_stack([lens_curve, ts]),
        np.column_stack([-lens_curve[::-1], ts[::-1]]),
    ])
    ax_ray.add_patch(Polygon(poly_pts, closed=True, facecolor="#1D4ED8", edgecolor=CYAN,
                             alpha=0.26, linewidth=1.9, zorder=3))
    ax_ray.plot([x_lens, x_lens], [-1.62, 1.62], color=CYAN, linestyle=":", linewidth=1.0, alpha=0.65, zorder=2)

    # Aperture stop blades
    ax_ray.add_patch(Rectangle((-0.09, h_ap), 0.18, 0.56, facecolor="#334155", edgecolor=TEXT_MUTED, lw=0.9, zorder=5))
    ax_ray.add_patch(Rectangle((-0.09, -h_ap - 0.56), 0.18, 0.56, facecolor="#334155", edgecolor=TEXT_MUTED, lw=0.9, zorder=5))

    # Sensor plane
    ax_ray.plot([x_sensor, x_sensor], [-1.65, 1.65], color=TEXT_MAIN, linewidth=3.2, zorder=4)
    ax_ray.text(x_sensor, 1.78, "Sensor\nPlane ($s_i$)", color=TEXT_MAIN, fontsize=10.0,
                ha="center", va="bottom", fontweight="bold")
    ax_ray.text(x_lens, 1.78, "Thin Lens\n($f = 85$ mm)", color=CYAN, fontsize=10.0,
                ha="center", va="bottom", fontweight="bold")

    # Ray bundles: each source on optical axis emits top/bottom marginal rays through ±h_ap
    def draw_bundle(x_obj: float, x_img: float, color: str, label: str, y_lbl: float, alpha_fill: float = 0.11) -> None:
        # Object-space cone
        ax_ray.fill([x_obj, x_lens, x_lens], [0.0, h_ap, -h_ap], color=color, alpha=alpha_fill, zorder=2)
        ax_ray.plot([x_obj, x_lens], [0.0, h_ap], color=color, linewidth=1.9, zorder=4)
        ax_ray.plot([x_obj, x_lens], [0.0, -h_ap], color=color, linewidth=1.9, zorder=4)
        ax_ray.plot([x_obj, x_lens], [0.0, 0.0], color=color, linewidth=0.9, alpha=0.5, zorder=3)
        # Image-space cone (extend past sensor if converging behind)
        x_end = max(x_img, x_sensor)
        y_top_end = h_ap * (1.0 - (x_end - x_lens) / (x_img - x_lens))
        ax_ray.fill([x_lens, x_end, x_end], [h_ap, y_top_end, -y_top_end], color=color, alpha=alpha_fill, zorder=2)
        ax_ray.plot([x_lens, x_end], [h_ap, y_top_end], color=color, linewidth=1.9, zorder=4)
        ax_ray.plot([x_lens, x_end], [-h_ap, -y_top_end], color=color, linewidth=1.9, zorder=4)
        # Highlight intersection on sensor plane
        y_s = abs(h_ap * (1.0 - (x_sensor - x_lens) / (x_img - x_lens)))
        if y_s > 0.04:
            ax_ray.plot([x_sensor, x_sensor], [-y_s, y_s], color=color, linewidth=6.2, alpha=0.85, zorder=6)
        ax_ray.scatter([x_obj], [0.0], s=110, color=color, edgecolor=BG_FIG, linewidth=1.1, zorder=7)
        ax_ray.scatter([x_img], [0.0], s=58, color=color, edgecolor=BG_FIG, linewidth=0.9, zorder=7)
        ax_ray.text(x_obj, y_lbl, label, color=color, fontsize=9.8, fontweight="bold", ha="center",
                    bbox=dict(boxstyle="round,pad=0.20", facecolor=BG_FIG, edgecolor=color, lw=0.7, alpha=0.9))

    draw_bundle(x_far, 2.08, AMBER, "Far BG\n($z > s_o$)", 0.56, alpha_fill=0.07)
    draw_bundle(x_focus, x_sensor, EMERALD, "In-Focus\n($z = s_o$)", -0.82, alpha_fill=0.10)
    draw_bundle(x_near, 3.68, CORAL, "Near FG\n($z < s_o$)", 1.05, alpha_fill=0.08)

    # Focal point marker f on optical axis
    ax_ray.scatter([1.48], [0.0], s=42, color=CYAN, marker="d", zorder=7)
    ax_ray.text(1.48, -0.26, r"$F'$", color=CYAN, fontsize=10.5, ha="center", fontweight="bold")

    # CoC bracket callout on right of sensor
    ax_ray.annotate(
        "Circle of Confusion\n(CoC blur disc)",
        xy=(x_sensor + 0.05, 0.36), xytext=(2.95, 1.05),
        color=CORAL, fontsize=9.3, fontweight="bold", ha="left",
        arrowprops=dict(arrowstyle="->", color=CORAL, lw=1.0),
        bbox=dict(boxstyle="round,pad=0.22", facecolor=BG_FIG, edgecolor=CORAL, lw=0.7, alpha=0.92),
        zorder=8,
    )
    ax_ray.annotate(
        "Sharp focus\npoint (CoC = 0)",
        xy=(x_sensor + 0.04, -0.02), xytext=(2.96, -1.08),
        color=EMERALD, fontsize=9.3, fontweight="bold", ha="left",
        arrowprops=dict(arrowstyle="->", color=EMERALD, lw=1.0),
        bbox=dict(boxstyle="round,pad=0.22", facecolor=BG_FIG, edgecolor=EMERALD, lw=0.7, alpha=0.92),
        zorder=8,
    )

    # Schematic distance arrows at bottom
    ax_ray.annotate("", xy=(x_focus, -1.98), xytext=(x_lens, -1.98),
                    arrowprops=dict(arrowstyle="<->", color=EMERALD, lw=1.3))
    ax_ray.text(0.5 * (x_focus + x_lens), -2.14, r"Focus distance  $s_o = 2.5\,\mathrm{m}$",
                color=EMERALD, fontsize=9.8, ha="center", va="top")

    ax_ray.annotate("", xy=(x_lens, -1.98), xytext=(x_sensor, -1.98),
                    arrowprops=dict(arrowstyle="<->", color=CYAN, lw=1.3))
    ax_ray.text(0.5 * (x_lens + x_sensor), -2.14, r"$s_i = 88.0\,\mathrm{mm}$",
                color=CYAN, fontsize=9.8, ha="center", va="top")

    ax_ray.set_title(
        "Thin-Lens Marginal Ray Geometry & Defocus Disc Formation",
        fontsize=13.5, fontweight="bold", pad=10,
    )
    ax_ray.set_xlabel(r"Optical axis position  $z$  (not to scale)", fontsize=11.0)
    ax_ray.set_yticks([])
    ax_ray.set_xticks([])
    ax_ray.grid(False)

    # --- Panel 2: Synthesized 7-Blade Polygonal Bokeh Plate ---
    ax_bok.imshow(bokeh_img, origin="upper", aspect="auto")
    ax_bok.set_title(
        "Pure-NumPy 7-Blade Iris Bokeh Render (f/1.4, $s_o = 2.5$ m)",
        fontsize=12.2, fontweight="bold", pad=9,
    )
    ax_bok.set_xticks([])
    ax_bok.set_yticks([])
    # Subtle in-image telemetry badge
    ax_bok.text(
        0.025, 0.055,
        "Back-to-front depth PSF  •  ACES filmic tone map",
        transform=ax_bok.transAxes, color="#E2E8F0", fontsize=8.8,
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#050814", edgecolor="#38BDF8", alpha=0.78, lw=0.7),
    )

    # --- Panel 3: Circle of Confusion vs Distance & DoF Threshold ---
    z_grid = np.linspace(1.2, 12.0, 500)
    f_stops = [
        (1.4, CORAL, r"$f/1.4$ (shallow DoF)"),
        (2.8, AMBER, r"$f/2.8$"),
        (5.6, CYAN, r"$f/5.6$"),
        (11.0, EMERALD, r"$f/11$ (deep DoF)"),
    ]
    for n_val, col, lbl in f_stops:
        c_um = circle_of_confusion_um(z_grid, f_mm=85.0, s_focus_m=2.5, f_number=n_val)
        ax_coc.plot(z_grid, c_um, color=col, linewidth=4.2, alpha=0.14, zorder=2)
        ax_coc.plot(z_grid, c_um, color=col, linewidth=2.0, label=lbl, zorder=3)

    # Acceptable full-frame sharpness threshold (30 um)
    ax_coc.axhline(30.0, color=TEXT_MAIN, linestyle="--", linewidth=1.2, alpha=0.80, zorder=4)
    ax_coc.text(11.85, 34.0, r"30 $\mu$m CoC limit (Full-Frame DoF)",
                color=TEXT_MAIN, fontsize=8.6, ha="right", va="bottom")

    # Shade f/1.4 DoF zone cleanly
    c_14 = circle_of_confusion_um(z_grid, 85.0, 2.5, 1.4)
    in_dof = c_14 <= 30.0
    if np.any(in_dof):
        z_lo, z_hi = float(z_grid[in_dof].min()), float(z_grid[in_dof].max())
        ax_coc.axvspan(z_lo, z_hi, color=CORAL, alpha=0.14, zorder=1)
        ax_coc.annotate(
            f"$f/1.4$ DoF\n≈ {(z_hi - z_lo)*100:.0f} cm",
            xy=(2.5, 29.0), xytext=(4.35, 68.0),
            color=CORAL, fontsize=8.8, ha="left", va="center", fontweight="bold",
            arrowprops=dict(arrowstyle="->", color=CORAL, lw=1.0),
            bbox=dict(boxstyle="round,pad=0.22", facecolor=BG_FIG, edgecolor=CORAL, lw=0.7, alpha=0.92),
            zorder=7,
        )

    ax_coc.set_xlim(1.2, 12.0)
    ax_coc.set_ylim(0.0, 220.0)
    ax_coc.set_title(
        r"Circle of Confusion $c(z)$ vs. Subject Distance ($85\,\mathrm{mm}$, $s_o = 2.5\,\mathrm{m}$)",
        fontsize=12.0, fontweight="bold", pad=9,
    )
    ax_coc.set_xlabel(r"Subject distance  $z$  (meters)", fontsize=10.5)
    ax_coc.set_ylabel(r"Blur diameter  $c(z)$  ($\mu$m)", fontsize=10.5)
    ax_coc.grid(True, alpha=0.45)
    ax_coc.legend(loc="upper right", fontsize=8.8, frameon=True,
                  facecolor="#0F172A", edgecolor=SPINE_COL, framealpha=0.92, ncol=2)

    # --- Footer Telemetry Strip ---
    fig.text(
        0.052, 0.032,
        "Live 60fps Lab: /lab   |   Pack 03 ($14 w/ ALGO14): yibai4.gumroad.com/l/nvhfdx",
        fontsize=9.4, color=TEXT_MUTED,
    )
    fig.text(
        0.968, 0.032,
        "Yibai Studio  •  github.com/yibai2175-ai/visual-algorithms-python",
        fontsize=9.4, color=CYAN, ha="right",
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=120, facecolor=BG_FIG)
    plt.close(fig)


def main() -> None:
    default_out = Path(__file__).resolve().parent.parent / "assets" / "thin_lens_bokeh_preview.png"
    parser = argparse.ArgumentParser(description="Render 1920x1080 Thin-Lens Bokeh teaser PNG.")
    parser.add_argument("--output", type=Path, default=default_out, help="Output PNG path.")
    args = parser.parse_args()

    render_preview(args.output)
    print(f"Saved Thin-Lens Bokeh preview -> {args.output}")


if __name__ == "__main__":
    main()
