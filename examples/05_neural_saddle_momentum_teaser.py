#!/usr/bin/env python3
"""
Yibai Studio — Free Visual Algorithms Teaser (MIT License)
05: Neural Saddle Point Escape — Vanilla SGD vs. Heavy-Ball Momentum vs. NAG

Pure Python + NumPy + Matplotlib (ZERO SciPy / ZERO LaTeX / TeXLive required).
Saves a crisp 1920x1080 Dark Cinema preview PNG by default.

Usage:
    python3 examples/05_neural_saddle_momentum_teaser.py
    python3 examples/05_neural_saddle_momentum_teaser.py --output custom.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import LinearSegmentedColormap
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
# Non-Convex Saddle Landscape & Optimizers
# ---------------------------------------------------------------------------
def loss_fn(x: np.ndarray | float, y: np.ndarray | float) -> np.ndarray | float:
    """Double-well saddle loss: f(x, y) = x^2 - y^2 + 0.15 * (x^4 + y^4)."""
    return x * x - y * y + 0.15 * (x**4 + y**4)


def grad_fn(x: float, y: float) -> tuple[float, float]:
    """Exact analytical gradient of f(x, y)."""
    gx = 2.0 * x + 0.6 * (x**3)
    gy = -2.0 * y + 0.6 * (y**3)
    return gx, gy


def run_optimizer(
    kind: str,
    x0: float = 1.65,
    y0: float = 0.022,
    lr: float = 0.055,
    beta: float = 0.86,
    n_steps: int = 80,
) -> dict[str, np.ndarray]:
    """Run Vanilla SGD, Heavy-Ball Momentum, or Nesterov AG from (x0, y0)."""
    xs = np.empty(n_steps + 1, dtype=np.float64)
    ys = np.empty(n_steps + 1, dtype=np.float64)
    losses = np.empty(n_steps + 1, dtype=np.float64)
    gnorms = np.empty(n_steps + 1, dtype=np.float64)

    x, y = x0, y0
    vx, vy = 0.0, 0.0
    for t in range(n_steps + 1):
        gx, gy = grad_fn(x, y)
        xs[t] = x
        ys[t] = y
        losses[t] = float(loss_fn(x, y))
        gnorms[t] = float(np.hypot(gx, gy))
        if t == n_steps:
            break

        if kind == "sgd":
            x -= lr * gx
            y -= lr * gy
        elif kind == "heavy_ball":
            vx = beta * vx + gx
            vy = beta * vy + gy
            x -= lr * vx
            y -= lr * vy
        elif kind == "nesterov":
            lgx, lgy = grad_fn(x - lr * beta * vx, y - lr * beta * vy)
            vx = beta * vx + lgx
            vy = beta * vy + lgy
            x -= lr * vx
            y -= lr * vy
        else:
            raise ValueError(f"Unknown optimizer: {kind}")

    return {"x": xs, "y": ys, "loss": losses, "gnorm": gnorms}


# ---------------------------------------------------------------------------
# Figure Builder
# ---------------------------------------------------------------------------
def render_preview(output_path: Path) -> None:
    configure_style()

    x0, y0, lr, beta, n_steps = 1.65, 0.0025, 0.055, 0.86, 75
    sgd = run_optimizer("sgd", x0, y0, lr, beta, n_steps)
    hb = run_optimizer("heavy_ball", x0, y0, lr, beta, n_steps)
    nag = run_optimizer("nesterov", x0, y0, lr, beta, n_steps)
    iters = np.arange(n_steps + 1)

    y_star = float(np.sqrt(10.0 / 3.0))
    f_star = float(loss_fn(0.0, y_star))

    # Exact 1920x1080 canvas (16 x 9 inches @ 120 dpi)
    fig = plt.figure(figsize=(16.0, 9.0), dpi=120)
    gs = gridspec.GridSpec(
        2, 2,
        figure=fig,
        width_ratios=[1.42, 1.0],
        height_ratios=[1.0, 1.0],
        wspace=0.26,
        hspace=0.33,
        left=0.055, right=0.968, top=0.835, bottom=0.108,
    )

    ax_map = fig.add_subplot(gs[:, 0])
    ax_loss = fig.add_subplot(gs[0, 1])
    ax_grad = fig.add_subplot(gs[1, 1])

    # --- Header & Studio Badge ---
    fig.text(
        0.055, 0.940,
        "Neural Saddle Point Escape: SGD vs. Heavy-Ball Momentum vs. NAG",
        fontsize=20.6, fontweight="bold", color=TEXT_MAIN,
    )
    fig.text(
        0.055, 0.892,
        r"$f(x,y) = x^2 - y^2 + 0.15(x^4 + y^4)$"
        rf"     |     $H(0,0) = \mathrm{{diag}}(+2, -2)$"
        rf"     |     $\eta = {lr},\ \beta = {beta},\ f^* = {f_star:.3f}$",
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

    # --- Panel 1: Contour Heatmap & Optimization Trajectories ---
    grid_x = np.linspace(-2.35, 2.35, 320)
    grid_y = np.linspace(-2.45, 2.45, 320)
    GX, GY = np.meshgrid(grid_x, grid_y)
    Z = loss_fn(GX, GY)

    cmap_loss = LinearSegmentedColormap.from_list(
        "yibai_saddle",
        ["#031026", "#0B2545", "#1E3A8A", "#334155", "#6B3F4A", "#9A5B25"],
    )
    levels = np.linspace(-1.7, 5.2, 34)
    im = ax_map.contourf(GX, GY, np.clip(Z, -1.7, 5.2), levels=levels, cmap=cmap_loss, alpha=0.92)
    ax_map.contour(GX, GY, Z, levels=[-1.5, -1.0, -0.5, 0.0, 0.5, 1.5, 2.8, 4.5],
                   colors="#CBD5E1", linewidths=0.65, alpha=0.32)
    # Zero-level separatrix through saddle
    ax_map.contour(GX, GY, Z, levels=[0.0], colors=["#E2E8F0"], linewidths=1.1, linestyles="--", alpha=0.55)

    # Eigenvector directions at saddle (0, 0)
    ax_map.annotate("", xy=(0.72, 0.0), xytext=(0.06, 0.0),
                    arrowprops=dict(arrowstyle="<-", color=CORAL, lw=1.4, alpha=0.85))
    ax_map.annotate("", xy=(0.0, 0.72), xytext=(0.0, 0.06),
                    arrowprops=dict(arrowstyle="->", color=EMERALD, lw=1.4, alpha=0.85))
    ax_map.text(0.42, -0.17, r"$\lambda_1 = +2$", color=CORAL, fontsize=8.8, ha="center", fontweight="bold")
    ax_map.text(-0.46, 0.44, r"$\lambda_2 = -2$", color=EMERALD, fontsize=8.8, ha="center", fontweight="bold")

    # Draw trajectory trails with subtle glow
    specs = [
        (sgd, CORAL, "Vanilla SGD (stalled)", "-"),
        (hb, CYAN, "Heavy-Ball Momentum", "-"),
        (nag, AMBER, "Nesterov AG", "--"),
    ]
    for data, col, label, ls in specs:
        ax_map.plot(data["x"], data["y"], color=col, linewidth=5.4, alpha=0.16, zorder=4)
        ax_map.plot(data["x"], data["y"], color=col, linewidth=2.3, linestyle=ls, label=label, zorder=5)
        ax_map.scatter(data["x"][::5], data["y"][::5], s=18, color=col, alpha=0.72, zorder=6)
        ax_map.scatter([data["x"][-1]], [data["y"][-1]], s=92, color=col, edgecolor=BG_FIG, linewidth=1.2, zorder=7)

    # Start, Saddle, and Global Minima markers
    ax_map.scatter([x0], [y0], s=110, color=TEXT_MAIN, edgecolor=BG_FIG, linewidth=1.3, zorder=8)
    ax_map.text(x0, y0 - 0.24, r"Start $\theta_0$", color=TEXT_MAIN, fontsize=9.8,
                ha="center", fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.18", facecolor=BG_FIG, edgecolor=TEXT_MAIN, lw=0.7, alpha=0.9))

    ax_map.scatter([0.0], [0.0], s=120, color=VIOLET, marker="X", edgecolor=BG_FIG, linewidth=1.0, zorder=8)
    ax_map.text(-0.22, -0.34, "Saddle\n$(0, 0)$", color=VIOLET, fontsize=9.3,
                ha="right", va="top", fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.18", facecolor=BG_FIG, edgecolor=VIOLET, lw=0.7, alpha=0.9))

    ax_map.scatter([0.0], [y_star], s=195, color=EMERALD, marker="*", edgecolor=BG_FIG, linewidth=0.9, zorder=8)
    ax_map.annotate(
        r"$M_+$ $(f^*=-1.67)$",
        xy=(0.0, y_star), xytext=(0.82, 2.02),
        color=EMERALD, fontsize=9.4, va="center", ha="left", fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=EMERALD, lw=1.0),
        bbox=dict(boxstyle="round,pad=0.20", facecolor=BG_FIG, edgecolor=EMERALD, lw=0.7, alpha=0.92),
        zorder=9,
    )
    ax_map.scatter([0.0], [-y_star], s=195, color=EMERALD, marker="*", edgecolor=BG_FIG, linewidth=0.9, zorder=8)
    ax_map.text(0.18, -y_star, r"$M_-$", color=EMERALD, fontsize=9.6, va="center", ha="left", fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.18", facecolor=BG_FIG, edgecolor=EMERALD, lw=0.7, alpha=0.9))

    cbar = fig.colorbar(im, ax=ax_map, pad=0.02, fraction=0.042)
    cbar.ax.tick_params(labelsize=8.8, colors=TEXT_MUTED)
    cbar.outline.set_edgecolor(SPINE_COL)
    cbar.set_label(r"Loss $f(x, y)$", fontsize=10.2, color=TEXT_MAIN)

    ax_map.set_xlim(-2.35, 2.35)
    ax_map.set_ylim(-2.45, 2.45)
    ax_map.set_title(
        r"Non-Convex Loss Contours & Optimization Trajectories ($t = 0 \rightarrow 75$)",
        fontsize=13.2, fontweight="bold", pad=10,
    )
    ax_map.set_xlabel(r"Parameter  $x$", fontsize=11.2)
    ax_map.set_ylabel(r"Parameter  $y$", fontsize=11.2)
    ax_map.legend(loc="lower left", fontsize=9.3, frameon=True,
                  facecolor="#0F172A", edgecolor=SPINE_COL, framealpha=0.94)

    # --- Panel 2: Loss vs Iteration ---
    for data, col, label, ls in specs:
        ax_loss.plot(iters, data["loss"], color=col, linewidth=4.4, alpha=0.15, zorder=2)
        ax_loss.plot(iters, data["loss"], color=col, linewidth=2.2, linestyle=ls, label=label, zorder=3)

    ax_loss.axhline(0.0, color=VIOLET, linestyle=":", linewidth=1.1, alpha=0.75)
    ax_loss.text(n_steps - 1.5, 0.24, "Saddle plateau ($f=0$)", color=VIOLET, fontsize=8.8, ha="right")
    ax_loss.axhline(f_star, color=EMERALD, linestyle="--", linewidth=1.0, alpha=0.70)
    ax_loss.text(n_steps - 1.5, f_star - 0.12, rf"Global min $f^* = {f_star:.2f}$", color=EMERALD, fontsize=8.8, ha="right", va="top")

    ax_loss.set_xlim(0, n_steps)
    ax_loss.set_ylim(-2.22, 4.35)
    ax_loss.set_title(
        r"Loss Convergence $f(\theta_t)$: Escape Latency Comparison",
        fontsize=12.2, fontweight="bold", pad=9,
    )
    ax_loss.set_xlabel(r"Iteration  $t$", fontsize=10.5)
    ax_loss.set_ylabel(r"Loss  $f(x_t, y_t)$", fontsize=10.5)
    ax_loss.grid(True, alpha=0.45)
    ax_loss.legend(loc="upper right", fontsize=8.8, frameon=True,
                   facecolor="#0F172A", edgecolor=SPINE_COL, framealpha=0.92)

    # --- Panel 3: Gradient Norm (Log Scale) ---
    for data, col, label, ls in specs:
        gn = np.maximum(data["gnorm"], 1e-4)
        ax_grad.semilogy(iters, gn, color=col, linewidth=4.4, alpha=0.15, zorder=2)
        ax_grad.semilogy(iters, gn, color=col, linewidth=2.2, linestyle=ls, label=label, zorder=3)

    # Point directly to the saddle plateau minimum of SGD gradient norm
    i_stall = int(np.argmin(sgd["gnorm"][10:55]) + 10)
    ax_grad.annotate(
        f"SGD stalled near saddle\n(min $\\|\\nabla f\\| = {sgd['gnorm'][i_stall]:.2f}$ at $t={i_stall}$)",
        xy=(i_stall, float(sgd["gnorm"][i_stall])), xytext=(22, 0.008),
        color=CORAL, fontsize=8.6, fontweight="bold", ha="center",
        arrowprops=dict(arrowstyle="->", color=CORAL, lw=1.0),
        bbox=dict(boxstyle="round,pad=0.22", facecolor=BG_FIG, edgecolor=CORAL, lw=0.65, alpha=0.92),
    )

    ax_grad.set_xlim(0, n_steps)
    ax_grad.set_ylim(1e-3, 15.0)
    ax_grad.set_title(
        r"Gradient Norm $\|\nabla f(\theta_t)\|_2$ (Log Scale)",
        fontsize=12.2, fontweight="bold", pad=9,
    )
    ax_grad.set_xlabel(r"Iteration  $t$", fontsize=10.5)
    ax_grad.set_ylabel(r"$\|\nabla f(\theta_t)\|_2$", fontsize=10.5)
    ax_grad.grid(True, which="both", alpha=0.35)

    # --- Footer Telemetry Strip ---
    fig.text(
        0.055, 0.032,
        "Live 60fps Lab: /lab?model=saddle   |   Pack 03 ($14 w/ ALGO14): yibai4.gumroad.com/l/nvhfdx",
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
    default_out = Path(__file__).resolve().parent.parent / "assets" / "neural_saddle_momentum_preview.png"
    parser = argparse.ArgumentParser(description="Render 1920x1080 Neural Saddle Escape teaser PNG.")
    parser.add_argument("--output", type=Path, default=default_out, help="Output PNG path.")
    args = parser.parse_args()

    render_preview(args.output)
    print(f"Saved Neural Saddle Momentum preview -> {args.output}")


if __name__ == "__main__":
    main()
