#!/usr/bin/env python3
"""
Yibai Studio — Free Visual Algorithms Teaser
8x8 Orthonormal 2D DCT Basis Grid & Zig-Zag Progressive Wave Synthesis

Pure Python + NumPy + Matplotlib + Pillow/FFmpeg (ZERO LaTeX / TeXLive required).

Usage:
    python3 examples/dct_8x8_wave_teaser.py --preview
    python3 examples/dct_8x8_wave_teaser.py --format gif --fps 12
    python3 examples/dct_8x8_wave_teaser.py --format mp4 --output dct_teaser.mp4
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as patches
from matplotlib.animation import FuncAnimation, FFMpegWriter, PillowWriter
import numpy as np


# ---------------------------------------------------------------------------
# Color Palette (Yibai Studio Dark Scientific Theme)
# ---------------------------------------------------------------------------
BG_FIG = "#050814"
BG_PANEL = "#0B1224"
GRID_COL = "#1E293B"
SPINE_COL = "#334155"
TEXT_MAIN = "#F8FAFC"
TEXT_MUTED = "#94A3B8"
CYAN = "#38BDF8"
EMERALD = "#34D399"
AMBER = "#FBBF24"


def configure_style() -> None:
    """Configure crisp, TeX-free Computer Modern math typography."""
    plt.rcParams.update({
        "text.usetex": False,
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "mathtext.fontset": "cm",
        "figure.facecolor": BG_FIG,
        "axes.facecolor": BG_PANEL,
        "axes.edgecolor": SPINE_COL,
        "axes.linewidth": 1.0,
        "axes.labelcolor": TEXT_MAIN,
        "xtick.color": TEXT_MUTED,
        "ytick.color": TEXT_MUTED,
        "text.color": TEXT_MAIN,
        "grid.color": GRID_COL,
        "grid.linestyle": "--",
        "grid.linewidth": 0.7,
        "savefig.facecolor": BG_FIG,
        "savefig.edgecolor": "none",
    })


# ---------------------------------------------------------------------------
# Orthonormal 8x8 Type-II 2D DCT Math Engine
# ---------------------------------------------------------------------------
def build_dct_matrix(n: int = 8) -> np.ndarray:
    """Return the orthonormal Type-II DCT matrix C (C @ C.T == I_n)."""
    u = np.arange(n, dtype=np.float64)[:, None]
    x = np.arange(n, dtype=np.float64)[None, :]
    alpha = np.where(u == 0, np.sqrt(1.0 / n), np.sqrt(2.0 / n))
    c_mat = alpha * np.cos(np.pi * (2.0 * x + 1.0) * u / (2.0 * n))
    ortho_err = float(np.max(np.abs(c_mat @ c_mat.T - np.eye(n))))
    if ortho_err >= 1e-13:
        raise RuntimeError(f"DCT matrix orthogonality check failed: {ortho_err:.3e}")
    return c_mat


def zigzag_order(n: int = 8) -> list[tuple[int, int]]:
    """Generate JPEG standard diagonal zig-zag traversal over (u, v) modes."""
    diags: list[list[tuple[int, int]]] = [[] for _ in range(2 * n - 1)]
    for u in range(n):
        for v in range(n):
            diags[u + v].append((u, v))
    order: list[tuple[int, int]] = []
    for idx, diag in enumerate(diags):
        order.extend(diag[::-1] if idx % 2 == 0 else diag)
    return order


def make_synthetic_block(n: int = 8) -> np.ndarray:
    """Generate an 8x8 signal block combining smooth envelope and sharp edge."""
    yy, xx = np.mgrid[0:n, 0:n]
    wave = 124.0 + 82.0 * np.exp(-((xx - 2.6) ** 2 + (yy - 3.1) ** 2) / 5.5) * np.cos(0.95 * xx - 0.35 * yy)
    step = np.where((xx + 0.6 * yy) > 6.6, 36.0, -18.0)
    return np.clip(wave + step, 0.0, 255.0)


def precompute_synthesis(n: int = 8) -> dict:
    """Precompute all 64 basis tiles, partial reconstructions, energy, and PSNR."""
    c_mat = build_dct_matrix(n)
    target = make_synthetic_block(n)
    coeffs = c_mat @ target @ c_mat.T
    zz = zigzag_order(n)

    # Verify Parseval energy conservation: ||X||_F^2 == ||F||_F^2
    spatial_energy = float(np.sum(target ** 2))
    spectral_energy = float(np.sum(coeffs ** 2))
    ac_energy_total = float(spectral_energy - coeffs[0, 0] ** 2)
    parseval_rel_err = abs(spatial_energy - spectral_energy) / spatial_energy
    if parseval_rel_err >= 1e-13:
        raise RuntimeError(f"Parseval check failed: rel_err={parseval_rel_err:.3e}")

    # Build tiled 8x8 grid of all 64 2D basis functions B_{u,v}(x, y)
    pad = 1
    tile = n + pad
    atlas = np.full((n * tile + pad, n * tile + pad), np.nan, dtype=np.float64)
    basis_modes: dict[tuple[int, int], np.ndarray] = {}
    for u in range(n):
        for v in range(n):
            b_uv = np.outer(c_mat[u], c_mat[v])
            basis_modes[(u, v)] = b_uv
            b_vis = b_uv / (np.max(np.abs(b_uv)) + 1e-12)
            r0 = pad + u * tile
            c0 = pad + v * tile
            atlas[r0 : r0 + n, c0 : c0 + n] = b_vis

    recons: list[np.ndarray] = []
    ac_energies_pct: list[float] = []
    total_energies_pct: list[float] = []
    psnrs_db: list[float] = []

    f_partial = np.zeros_like(coeffs)
    for k_idx, (u, v) in enumerate(zz, start=1):
        f_partial[u, v] = coeffs[u, v]
        rec = c_mat.T @ f_partial @ c_mat
        recons.append(np.clip(rec, 0.0, 255.0))
        e_tot_val = float(np.sum(f_partial ** 2))
        e_ac_val = max(0.0, e_tot_val - coeffs[0, 0] ** 2)
        total_energies_pct.append(100.0 * e_tot_val / spectral_energy)
        ac_energies_pct.append(100.0 * e_ac_val / max(ac_energy_total, 1e-12))
        mse = float(np.mean((target - rec) ** 2))
        psnr = 65.0 if mse < 1e-12 else min(65.0, float(10.0 * np.log10((255.0 ** 2) / mse)))
        psnrs_db.append(psnr)

    return {
        "n": n,
        "tile": tile,
        "pad": pad,
        "target": target,
        "coeffs": coeffs,
        "zz": zz,
        "atlas": atlas,
        "basis_modes": basis_modes,
        "recons": recons,
        "ac_energies_pct": np.array(ac_energies_pct, dtype=np.float64),
        "total_energies_pct": np.array(total_energies_pct, dtype=np.float64),
        "psnrs_db": np.array(psnrs_db, dtype=np.float64),
        "ortho_err": float(np.max(np.abs(c_mat @ c_mat.T - np.eye(n)))),
        "parseval_rel_err": parseval_rel_err,
    }


# ---------------------------------------------------------------------------
# Figure Assembly & Frame Updater
# ---------------------------------------------------------------------------
def build_figure_and_updater(
    n_frames: int = 64,
    dpi: int = 120,
):
    """Construct the 16:9 scientific dashboard and per-frame updater."""
    configure_style()
    data = precompute_synthesis(8)
    n = data["n"]
    tile = data["tile"]
    pad = data["pad"]
    zz = data["zz"]

    mode_indices = np.linspace(0, 63, n_frames, dtype=int)
    preview_mode_idx = 15  # k = 16 modes milestone
    preview_frame_idx = int(np.argmin(np.abs(mode_indices - preview_mode_idx)))

    fig = plt.figure(figsize=(12.8, 7.2), dpi=dpi)
    gs = gridspec.GridSpec(
        2, 2,
        figure=fig,
        width_ratios=[1.08, 1.12],
        height_ratios=[2.32, 1.18],
        hspace=0.36,
        wspace=0.22,
        left=0.055, right=0.965, top=0.822, bottom=0.105,
    )

    ax_atlas = fig.add_subplot(gs[0, 0])
    gs_right = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=gs[0, 1], wspace=0.24)
    ax_mode = fig.add_subplot(gs_right[0, 0])
    ax_recon = fig.add_subplot(gs_right[0, 1])
    ax_target = fig.add_subplot(gs_right[0, 2])
    ax_curve = fig.add_subplot(gs[1, :])

    # --- Header & Branding ---
    fig.text(
        0.055, 0.942,
        "JPEG 64-Wave 2D DCT Basis & Zig-Zag Spectral Synthesis",
        fontsize=16.5, fontweight="bold", color=TEXT_MAIN,
    )
    fig.text(
        0.055, 0.896,
        r"$F = C X C^T,\ \ \hat{X}_k = \sum_{i=1}^{k} F_{u_i,v_i}\,(C_{u_i}^T \otimes C_{v_i})$"
        f"   |   Ortho err: {data['ortho_err']:.1e}   |   Parseval rel err: {data['parseval_rel_err']:.1e}",
        fontsize=10.2, color=TEXT_MUTED,
    )
    fig.text(
        0.965, 0.942,
        "YIBAI STUDIO",
        fontsize=10.5, fontweight="bold", color=CYAN, ha="right",
        bbox=dict(boxstyle="round,pad=0.34", facecolor="#0F2942", edgecolor=CYAN, linewidth=0.9),
    )
    fig.text(
        0.965, 0.896,
        "Free Visual Algorithms Sample • Pure NumPy",
        fontsize=8.8, color=TEXT_MUTED, ha="right",
    )

    # --- Panel 1: 8x8 Orthonormal Basis Grid ---
    cmap_basis = plt.get_cmap("coolwarm").copy()
    cmap_basis.set_bad(color="#0F172A")
    ax_atlas.imshow(data["atlas"], cmap=cmap_basis, vmin=-1.0, vmax=1.0, interpolation="nearest")
    ax_atlas.set_title("64 Orthonormal 2D Cosine Basis Modes  $(u, v)$", fontsize=11.5, fontweight="bold", pad=8)

    centers = [pad + i * tile + (n - 1) / 2.0 for i in range(n)]
    ax_atlas.set_xticks(centers)
    ax_atlas.set_xticklabels([str(i) for i in range(n)], fontsize=8.5)
    ax_atlas.set_yticks(centers)
    ax_atlas.set_yticklabels([str(i) for i in range(n)], fontsize=8.5)
    ax_atlas.set_xlabel(r"Horizontal frequency index $v$", fontsize=9.8)
    ax_atlas.set_ylabel(r"Vertical frequency index $u$", fontsize=9.8)

    zz_line, = ax_atlas.plot([], [], color=AMBER, linewidth=1.7, alpha=0.88, marker="o", markersize=2.6, zorder=4)
    active_box = patches.Rectangle(
        (0, 0), n - 0.1, n - 0.1,
        linewidth=2.2, edgecolor=CYAN, facecolor="none", zorder=5,
    )
    ax_atlas.add_patch(active_box)

    # --- Panel 2: Active Mode, Partial Reconstruction, Ground Truth ---
    im_mode = ax_mode.imshow(np.zeros((n, n)), cmap="coolwarm", vmin=-0.35, vmax=0.35, interpolation="nearest")
    ax_mode.set_title("Active Wave", fontsize=10.5, fontweight="bold", pad=7)
    ax_mode.set_xticks([])
    ax_mode.set_yticks([])
    lbl_mode = ax_mode.text(
        0.5, -0.14, "", transform=ax_mode.transAxes,
        ha="center", va="top", fontsize=8.5, family="monospace", color=CYAN,
    )

    im_recon = ax_recon.imshow(np.zeros((n, n)), cmap="inferno", vmin=0.0, vmax=255.0, interpolation="nearest")
    ax_recon.set_title(r"Synthesis $\hat{X}_k$", fontsize=10.5, fontweight="bold", pad=7)
    ax_recon.set_xticks([])
    ax_recon.set_yticks([])
    lbl_recon = ax_recon.text(
        0.5, -0.14, "", transform=ax_recon.transAxes,
        ha="center", va="top", fontsize=8.5, family="monospace", color=EMERALD,
    )

    ax_target.imshow(data["target"], cmap="inferno", vmin=0.0, vmax=255.0, interpolation="nearest")
    ax_target.set_title(r"Target $X$", fontsize=10.5, fontweight="bold", pad=7)
    ax_target.set_xticks([])
    ax_target.set_yticks([])
    ax_target.text(
        0.5, -0.14, "8x8 Block\n[0, 255]", transform=ax_target.transAxes,
        ha="center", va="top", fontsize=8.5, family="monospace", color=TEXT_MUTED,
    )

    # --- Panel 3: Cumulative AC Spectral Energy & PSNR Curve ---
    ks = np.arange(1, 65)
    ax_curve.plot(ks, data["ac_energies_pct"], color=CYAN, linewidth=1.2, alpha=0.25)
    energy_trace, = ax_curve.plot([], [], color=CYAN, linewidth=2.4, label="AC Energy Captured (%)")
    energy_head, = ax_curve.plot([], [], "o", color=CYAN, markersize=7.0, markeredgecolor="#FFFFFF", markeredgewidth=0.9, zorder=5)
    ax_curve.axhline(95.0, color=AMBER, linestyle=":", linewidth=1.1, alpha=0.75, label="95% AC Threshold")
    ax_curve.set_xlim(1, 64)
    ax_curve.set_ylim(-4.0, 106.0)
    ax_curve.set_xlabel(r"Zig-Zag Wave Count $k \in [1, 64]$", fontsize=10.0)
    ax_curve.set_ylabel("AC Energy (%)", fontsize=10.0, color=CYAN)
    ax_curve.set_title("Zig-Zag AC Energy Compaction & Reconstruction Fidelity (PSNR)", fontsize=11.0, fontweight="bold", pad=6)
    ax_curve.grid(True, alpha=0.45)

    ax_psnr = ax_curve.twinx()
    ax_psnr.plot(ks, data["psnrs_db"], color=EMERALD, linewidth=1.1, linestyle="--", alpha=0.25)
    psnr_trace, = ax_psnr.plot([], [], color=EMERALD, linewidth=2.0, linestyle="--", label="PSNR (dB)")
    psnr_head, = ax_psnr.plot([], [], "s", color=EMERALD, markersize=6.0, zorder=5)
    ax_psnr.set_ylim(10.0, 68.0)
    ax_psnr.set_ylabel("PSNR (dB)", fontsize=10.0, color=EMERALD)
    ax_psnr.tick_params(axis="y", colors=EMERALD)
    ax_psnr.spines["right"].set_color(EMERALD)
    ax_psnr.spines["top"].set_visible(False)

    k_cursor = ax_curve.axvline(1, color=AMBER, linestyle="-.", linewidth=1.1, alpha=0.65)
    telemetry_box = ax_curve.text(
        0.985, 0.14, "", transform=ax_curve.transAxes,
        ha="right", va="bottom", fontsize=8.8, family="monospace", color=TEXT_MAIN,
        bbox=dict(boxstyle="round,pad=0.38", facecolor="#081022", edgecolor=SPINE_COL, alpha=0.92),
    )

    h1, l1 = ax_curve.get_legend_handles_labels()
    h2, l2 = ax_psnr.get_legend_handles_labels()
    ax_curve.legend(h1 + h2, l1 + l2, loc="lower left", ncol=3, frameon=True, facecolor="#081022", edgecolor=SPINE_COL, fontsize=8.3)

    fig.text(
        0.965, 0.018,
        "Yibai Studio  |  Visual Algorithms & Quantum Python Suite (Free Teaser)",
        fontsize=8.5, color="#64748B", ha="right",
    )

    def update(frame_num: int):
        idx = int(mode_indices[frame_num])
        k_val = idx + 1
        u_cur, v_cur = zz[idx]

        xs_path = [pad + v * tile + (n - 1) / 2.0 for (_, v) in zz[:k_val]]
        ys_path = [pad + u * tile + (n - 1) / 2.0 for (u, _) in zz[:k_val]]
        zz_line.set_data(xs_path, ys_path)
        active_box.set_xy((pad + v_cur * tile - 0.5, pad + u_cur * tile - 0.5))

        b_cur = data["basis_modes"][(u_cur, v_cur)]
        f_uv = float(data["coeffs"][u_cur, v_cur])
        e_ac_pct = float(data["ac_energies_pct"][idx])
        e_tot_pct = float(data["total_energies_pct"][idx])
        psnr = float(data["psnrs_db"][idx])

        im_mode.set_data(b_cur)
        lbl_mode.set_text(f"(u,v)=({u_cur},{v_cur})\nF={f_uv:+.1f}")

        im_recon.set_data(data["recons"][idx])
        lbl_recon.set_text(f"k = {k_val}/64\nPSNR {psnr:.1f} dB")

        k_slice = ks[:k_val]
        energy_trace.set_data(k_slice, data["ac_energies_pct"][:k_val])
        energy_head.set_data([k_val], [e_ac_pct])
        psnr_trace.set_data(k_slice, data["psnrs_db"][:k_val])
        psnr_head.set_data([k_val], [psnr])
        k_cursor.set_xdata([k_val, k_val])

        telemetry_box.set_text(
            f"k = {k_val:2d}/64 | ({u_cur},{v_cur}) | "
            f"AC = {e_ac_pct:5.1f}% | Total = {e_tot_pct:5.2f}% | PSNR = {psnr:5.2f} dB"
        )
        return (
            zz_line, active_box, im_mode, lbl_mode, im_recon, lbl_recon,
            energy_trace, energy_head, psnr_trace, psnr_head, k_cursor, telemetry_box,
        )

    return fig, update, preview_frame_idx


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Yibai Studio Free Teaser: 8x8 Orthonormal 2D DCT Basis & Zig-Zag Synthesis"
    )
    parser.add_argument(
        "--preview",
        action="store_true",
        help="Render a single crisp PNG preview frame (k=16) and exit 0.",
    )
    parser.add_argument(
        "--format",
        choices=["auto", "mp4", "gif"],
        default="auto",
        help="Animation format when not using --preview (default: auto -> mp4 if ffmpeg present, else gif).",
    )
    parser.add_argument("--fps", type=int, default=12, help="Animation FPS (default: 12).")
    parser.add_argument("--frames", type=int, default=64, help="Total animation frames (default: 64).")
    parser.add_argument("--dpi", type=int, default=120, help="Output DPI (default: 120).")
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Optional output file path (defaults to script directory).",
    )
    args = parser.parse_args()

    script_dir = Path(__file__).resolve().parent
    fig, update, preview_idx = build_figure_and_updater(n_frames=args.frames, dpi=args.dpi)

    if args.preview:
        out_path = Path(args.output) if args.output else (script_dir / "dct_8x8_wave_teaser_preview.png")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        update(preview_idx)
        fig.savefig(out_path, dpi=max(args.dpi, 140))
        plt.close(fig)
        size_kb = out_path.stat().st_size / 1024.0
        print(f"[Yibai Studio] Exported 8x8 DCT preview PNG: {out_path} ({size_kb:.1f} KB)")
        return

    anim = FuncAnimation(fig, update, frames=args.frames, interval=1000 / args.fps, blit=False)
    fmt = args.format
    if fmt == "auto":
        fmt = "mp4" if shutil.which("ffmpeg") else "gif"

    ext = ".mp4" if fmt == "mp4" else ".gif"
    out_path = Path(args.output) if args.output else (script_dir / f"dct_8x8_wave_teaser{ext}")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if fmt == "mp4":
        writer = FFMpegWriter(
            fps=args.fps,
            codec="libx264",
            extra_args=["-pix_fmt", "yuv420p", "-crf", "19"],
            metadata={"title": "8x8 2D DCT Basis & Zig-Zag Synthesis", "artist": "Yibai Studio"},
        )
        anim.save(str(out_path), writer=writer, dpi=args.dpi)
    else:
        writer = PillowWriter(fps=args.fps)
        anim.save(str(out_path), writer=writer, dpi=args.dpi)

    plt.close(fig)
    size_kb = out_path.stat().st_size / 1024.0
    print(f"[Yibai Studio] Exported animation ({fmt.upper()}): {out_path} ({size_kb:.1f} KB)")


if __name__ == "__main__":
    main()
