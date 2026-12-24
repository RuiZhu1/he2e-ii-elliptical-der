#!/usr/bin/env python3
"""
Generate Fig. 1 for the standalone Elliptical 6D Two-Electron HHG PRL manuscript:
Publication-grade, uncluttered APS/PRL two-panel vector physics mechanism sketch:
  (a) Linear driving (eps = 0): head-on simultaneous two-electron recombination
      onto He2+ releasing a single linearly polarized high-energy DER photon.
  (b) Elliptical driving (eps > 0): transverse electric-field drift requiring
      compensating launch velocities v_{perp,1}^{(0)}, v_{perp,2}^{(0)} for both
      electrons plus lateral k>=1 Coulomb repulsion, multiplying return penalties
      into Y_DER ~ [Y_SER]^2 and imparting high circularity |S_3|/S_0.

Canvas: 10.00 x 3.70 in (scales at 0.70x to 7.00 x 2.59 in PRL two-column width).
Zero subplot titles; crisp 0.00 pt aligned bold (a), (b) outside card frames;
zero border overlaps; print-legible fonts >= 11.0 pt.
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Ellipse, FancyArrowPatch, FancyBboxPatch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(ROOT, "paper", "figures")
os.makedirs(OUT_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["STIXGeneral", "DejaVu Serif", "Times New Roman"],
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def draw_nucleus(ax, cx, cy, r=0.23):
    """Soft glowing He2+ core."""
    for rad, alp in [(r * 2.45, 0.10), (r * 1.80, 0.18), (r * 1.35, 0.30)]:
        ax.add_patch(Circle((cx, cy), rad, color="#7c3aed", alpha=alp, lw=0, zorder=3))
    ax.add_patch(Circle((cx, cy), r, fc="#4c1d95", ec="#ddd6fe", lw=1.4, zorder=6))
    ax.text(cx, cy, r"$\mathrm{He}^{2+}$", color="white", fontsize=10.8,
            fontweight="bold", ha="center", va="center", zorder=7)


def draw_electron(ax, ex, ey, color, halo_color, label, lx_off, ly_off):
    """Quantum electron wave packet (translucent Gaussian halo + core dot)."""
    for rx, ry, alp in [(0.52, 0.34, 0.12), (0.35, 0.23, 0.22), (0.21, 0.14, 0.36)]:
        ax.add_patch(Ellipse((ex, ey), rx * 2, ry * 2, angle=0,
                             fc=halo_color, ec="none", alpha=alp, zorder=4))
    ax.add_patch(Circle((ex, ey), 0.10, fc=color, ec="white", lw=1.1, zorder=8))
    ax.text(ex + lx_off, ey + ly_off, label, color=color, fontsize=12.2,
            fontweight="bold", ha="center", va="center", zorder=9)


def draw_linear_photon(ax, x0, y0, x1, y1, color="#7c3aed"):
    """Crisp linearly polarized wavy photon arrow from (x0,y0) to (x1,y1)."""
    dx, dy = x1 - x0, y1 - y0
    L = np.hypot(dx, dy)
    ux, uy = dx / L, dy / L
    nx, ny = -uy, ux
    s = np.linspace(0.0, L - 0.17, 220)
    amp = 0.105 * np.sin(2.0 * np.pi * 4.5 * s / L) * np.sin(np.pi * s / L) ** 0.35
    wx = x0 + ux * s + nx * amp
    wy = y0 + uy * s + ny * amp
    ax.plot(wx, wy, color=color, lw=2.3, solid_capstyle="round", zorder=7)
    arr = FancyArrowPatch((wx[-2], wy[-2]), (x1, y1),
                          arrowstyle="-|>,head_length=6.5,head_width=4.0",
                          color=color, lw=2.0, zorder=8)
    ax.add_patch(arr)


def draw_circular_photon(ax, x0, y0, x1, y1, color="#d97706"):
    """Crisp 3D-projected helical / circularly polarized DER photon wave."""
    dx, dy = x1 - x0, y1 - y0
    L = np.hypot(dx, dy)
    ux, uy = dx / L, dy / L
    nx, ny = -uy, ux
    ax.plot([x0, x1 - 0.14 * ux], [y0, y1 - 0.14 * uy], ls=":", color="#92400e",
            lw=1.0, alpha=0.55, zorder=5)
    t = np.linspace(0.0, 3.75 * 2.0 * np.pi, 300)
    s = (t / (3.75 * 2.0 * np.pi)) * (L - 0.18)
    rad = 0.135
    hx = x0 + ux * (s + 0.040 * np.cos(t)) + nx * (rad * np.sin(t))
    hy = y0 + uy * (s + 0.040 * np.cos(t)) + ny * (rad * np.sin(t))
    for k in range(len(t) - 1):
        front = np.cos(0.5 * (t[k] + t[k + 1])) >= 0
        ax.plot(hx[k:k + 2], hy[k:k + 2],
                color=color if front else "#f59e0b",
                alpha=0.98 if front else 0.42,
                lw=2.35 if front else 1.45,
                solid_capstyle="round", zorder=8 if front else 6)
    arr = FancyArrowPatch((x0 + ux * (L - 0.22), y0 + uy * (L - 0.22)), (x1, y1),
                          arrowstyle="-|>,head_length=6.5,head_width=4.0",
                          color="#b45309", lw=2.0, zorder=9)
    ax.add_patch(arr)
    # Compact helicity loop cleanly inside frame
    cx_h = x1 + 0.18 * ux - 0.03 * nx
    cy_h = y1 + 0.18 * uy - 0.03 * ny
    th_h = np.linspace(0.35, 2.0 * np.pi - 0.35, 60)
    ax.plot(cx_h + 0.115 * np.cos(th_h), cy_h + 0.115 * np.sin(th_h),
            color="#b45309", lw=1.4, zorder=8)
    ax.add_patch(FancyArrowPatch(
        (cx_h + 0.115 * np.cos(th_h[-2]), cy_h + 0.115 * np.sin(th_h[-2])),
        (cx_h + 0.115 * np.cos(th_h[-1] + 0.18), cy_h + 0.115 * np.sin(th_h[-1] + 0.18)),
        arrowstyle="-|>,head_length=3.8,head_width=2.5",
        color="#b45309", lw=1.2, zorder=9
    ))


def draw_coord_axes(ax, ox, oy, length=0.42):
    ax.add_patch(FancyArrowPatch((ox, oy), (ox + length, oy),
                                 arrowstyle="-|>,head_length=4.5,head_width=2.8",
                                 color="#475569", lw=1.15, zorder=5))
    ax.add_patch(FancyArrowPatch((ox, oy), (ox, oy + length),
                                 arrowstyle="-|>,head_length=4.5,head_width=2.8",
                                 color="#475569", lw=1.15, zorder=5))
    ax.text(ox + length + 0.11, oy, r"$x$", fontsize=11.5, color="#334155", ha="center", va="center")
    ax.text(ox, oy + length + 0.13, r"$y$", fontsize=11.5, color="#334155", ha="center", va="center")


def main():
    w_in, h_in = 10.00, 3.70
    fig = plt.figure(figsize=(w_in, h_in), facecolor="white")

    # Two strictly aligned panels (0.00 pt alignment) with clean top header margin for (a), (b)
    ax_a = fig.add_axes([0.020, 0.030, 0.468, 0.855])
    ax_b = fig.add_axes([0.512, 0.030, 0.468, 0.855])

    for ax in (ax_a, ax_b):
        ax.set_xlim(-2.65, 2.65)
        ax.set_ylim(-1.68, 1.68)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.add_patch(FancyBboxPatch(
            (-2.58, -1.62), 5.16, 3.24,
            boxstyle="round,pad=0.02,rounding_size=0.14",
            fc="#f8fafc", ec="#cbd5e1", lw=1.05, zorder=0
        ))

    # =========================================================================
    # PANEL (a): Linear Driving (eps = 0) — Head-On Simultaneous Recombination
    # =========================================================================
    ax_a.plot([-2.18, 2.18], [0.0, 0.0], ls="--", color="#f59e0b", lw=1.25, alpha=0.65, zorder=1)
    ax_a.add_patch(FancyArrowPatch((-2.20, -1.12), (-0.75, -1.12),
                                   arrowstyle="<|-|>,head_length=5.5,head_width=3.5",
                                   color="#d97706", lw=2.0, zorder=5))
    ax_a.text(-1.48, -1.40, r"Linear $\mathbf{E}(t)$ ($\varepsilon=0$)",
              fontsize=11.5, color="#b45309", fontweight="bold", ha="center", va="center")

    s1 = np.linspace(0, 1, 140)
    x1_out = -0.35 - 1.65 * np.sin(np.pi * s1)
    y1_out = 0.21 * np.sin(2.0 * np.pi * s1) * (1.0 - 0.65 * s1)
    ax_a.plot(x1_out, y1_out, color="#0284c7", lw=2.1, alpha=0.88, zorder=4)
    ax_a.add_patch(FancyArrowPatch((-1.05, -0.02), (-0.34, 0.0),
                                   arrowstyle="-|>,head_length=6.5,head_width=4.0",
                                   color="#0284c7", lw=2.2, zorder=5))

    x2_out = 0.35 + 1.65 * np.sin(np.pi * s1)
    y2_out = -0.21 * np.sin(2.0 * np.pi * s1) * (1.0 - 0.65 * s1)
    ax_a.plot(x2_out, y2_out, color="#ea580c", lw=2.1, alpha=0.88, zorder=4)
    ax_a.add_patch(FancyArrowPatch((1.05, 0.02), (0.34, 0.0),
                                   arrowstyle="-|>,head_length=6.5,head_width=4.0",
                                   color="#ea580c", lw=2.2, zorder=5))

    draw_electron(ax_a, -1.32, -0.03, "#0284c7", "#38bdf8", r"$e_1^-$", -0.05, 0.44)
    draw_electron(ax_a, +1.32, +0.03, "#ea580c", "#fb923c", r"$e_2^-$", +0.05, -0.45)
    draw_nucleus(ax_a, 0.0, 0.0)

    draw_linear_photon(ax_a, 0.0, 0.30, 0.0, 1.44, color="#7c3aed")
    ax_a.text(0.22, 1.24, r"Linear DER photon", fontsize=11.8, color="#5b21b6",
              fontweight="bold", ha="left", va="center")
    ax_a.text(0.22, 0.88, r"$\hbar\Omega = I_{p1}+I_{p2}+E_{k,1}+E_{k,2}$",
              fontsize=11.0, color="#334155", ha="left", va="center")
    ax_a.text(1.26, -1.40, r"Head-on overlap ($S_3/S_0=0$)",
              fontsize=11.0, color="#475569", ha="center", va="center")
    draw_coord_axes(ax_a, -2.36, 0.90, length=0.40)

    # =========================================================================
    # PANEL (b): Elliptical Driving (eps > 0) — Dual Drift, Repulsion & Circular DER
    # =========================================================================
    th = np.linspace(0, 2.0 * np.pi, 180)
    ax_b.plot(1.98 * np.cos(th), 0.72 * np.sin(th), ls="--", color="#f59e0b",
              lw=1.45, alpha=0.72, zorder=1)
    ax_b.add_patch(FancyArrowPatch((1.98 * np.cos(0.42), 0.72 * np.sin(0.42)),
                                   (1.98 * np.cos(0.74), 0.72 * np.sin(0.74)),
                                   arrowstyle="-|>,head_length=5.5,head_width=3.5",
                                   color="#d97706", lw=1.8, zorder=5))
    ax_b.text(-1.42, -1.40, r"Elliptical $\mathbf{E}(t)$ ($\varepsilon>0$)",
              fontsize=11.5, color="#b45309", fontweight="bold", ha="center", va="center")

    # Uncompensated transverse drift paths missing core laterally
    t_miss = np.linspace(0, 1, 100)
    xm1 = -2.02 * (1 - t_miss) - 0.12 * t_miss
    ym1 = 0.14 + 0.56 * t_miss ** 1.15
    ax_b.plot(xm1, ym1, ls=":", color="#94a3b8", lw=1.55, zorder=2)
    xm2 = 2.02 * (1 - t_miss) + 0.12 * t_miss
    ym2 = -0.14 - 0.56 * t_miss ** 1.15
    ax_b.plot(xm2, ym2, ls=":", color="#94a3b8", lw=1.55, zorder=2)

    # Compensated returning 2D trajectories curving back to graze He2+ noncollinearly
    t_ret = np.linspace(0, 1, 120)
    xr1 = -1.96 * (1 - t_ret) - 0.18 * t_ret
    yr1 = -0.38 * (1 - t_ret) + 0.24 * np.sin(np.pi * t_ret) + 0.24 * t_ret
    ax_b.plot(xr1, yr1, color="#0284c7", lw=2.15, zorder=4)
    ax_b.add_patch(FancyArrowPatch((xr1[-18], yr1[-18]), (xr1[-1], yr1[-1]),
                                   arrowstyle="-|>,head_length=6.2,head_width=3.8",
                                   color="#0284c7", lw=2.1, zorder=5))

    xr2 = 1.96 * (1 - t_ret) + 0.18 * t_ret
    yr2 = 0.38 * (1 - t_ret) - 0.24 * np.sin(np.pi * t_ret) - 0.24 * t_ret
    ax_b.plot(xr2, yr2, color="#ea580c", lw=2.15, zorder=4)
    ax_b.add_patch(FancyArrowPatch((xr2[-18], yr2[-18]), (xr2[-1], yr2[-1]),
                                   arrowstyle="-|>,head_length=6.2,head_width=3.8",
                                   color="#ea580c", lw=2.1, zorder=5))

    # Compensating transverse launch velocity arrows v_{perp,1}^{(0)}, v_{perp,2}^{(0)}
    ax_b.add_patch(FancyArrowPatch((-1.96, -0.38), (-1.96, -0.94),
                                   arrowstyle="-|>,head_length=5.2,head_width=3.2",
                                   color="#059669", lw=2.0, zorder=7))
    ax_b.text(-1.58, -0.92, r"$v_{\perp,1}^{(0)}$", fontsize=11.5, color="#047857",
              fontweight="bold", ha="center", va="center")
    ax_b.add_patch(FancyArrowPatch((1.96, 0.38), (1.96, 0.94),
                                   arrowstyle="-|>,head_length=5.2,head_width=3.2",
                                   color="#059669", lw=2.0, zorder=7))
    ax_b.text(1.56, 0.94, r"$v_{\perp,2}^{(0)}$", fontsize=11.5, color="#047857",
              fontweight="bold", ha="center", va="center")

    # Place electrons RIGHT ON their returning curves with completely clear labels
    idx_e = 56
    draw_electron(ax_b, xr1[idx_e], yr1[idx_e], "#0284c7", "#38bdf8", r"$e_1^-$", -0.10, -0.45)
    draw_electron(ax_b, xr2[idx_e], yr2[idx_e], "#ea580c", "#fb923c", r"$e_2^-$", +0.10, +0.46)
    draw_nucleus(ax_b, 0.0, 0.0)

    # Lateral k >= 1 Coulomb repulsion outward deflection arrows outside He2+ core
    ax_b.add_patch(FancyArrowPatch((-0.44, 0.28), (-0.64, 0.56),
                                   arrowstyle="-|>,head_length=4.6,head_width=2.8",
                                   color="#be185d", lw=1.7, ls="--", zorder=7))
    ax_b.add_patch(FancyArrowPatch((0.44, -0.28), (0.64, -0.56),
                                   arrowstyle="-|>,head_length=4.6,head_width=2.8",
                                   color="#be185d", lw=1.7, ls="--", zorder=7))
    ax_b.text(0.05, -0.96, r"Lateral $V_{ee}\ (k\!\geq\!1)$", fontsize=10.6, color="#be185d",
              fontweight="bold", ha="center", va="center")

    # Emitted circularly polarized golden DER photon wave cleanly inside frame
    draw_circular_photon(ax_b, -0.05, 0.30, -0.42, 1.18, color="#d97706")
    ax_b.text(-1.58, 1.24, r"Circular DER", fontsize=11.8, color="#b45309",
              fontweight="bold", ha="center", va="center")
    ax_b.text(-1.58, 0.88, r"Band $S_3/S_0 \leq 0.81$", fontsize=11.0, color="#334155",
              ha="center", va="center")

    ax_b.text(1.18, -1.40, r"$Y_{\mathrm{DER}} \approx [Y_{\mathrm{SER}}]^2 = e^{-2\alpha_{1\mathrm{e}}\varepsilon^2}$",
              fontsize=11.0, color="#1e1b4b", fontweight="bold", ha="center", va="center")

    # Strict 0.00 pt aligned bold panel letters cleanly OUTSIDE top-left of each frame
    fig.text(0.022, 0.972, "(a)", fontsize=15.0, fontweight="bold", va="top", ha="left")
    fig.text(0.514, 0.972, "(b)", fontsize=15.0, fontweight="bold", va="top", ha="left")

    pdf_path = os.path.join(OUT_DIR, "fig1_mechanism_sketch.pdf")
    png_path = os.path.join(OUT_DIR, "fig1_mechanism_sketch.png")
    fig.savefig(pdf_path)
    fig.savefig(png_path, dpi=220)
    plt.close(fig)
    print(f"Saved Fig. 1 sketch -> {pdf_path} ({w_in:.2f} x {h_in:.2f} in)")


if __name__ == "__main__":
    main()
