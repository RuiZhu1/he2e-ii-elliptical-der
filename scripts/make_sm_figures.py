#!/usr/bin/env python3
"""
Generate publication-grade Supplemental Material figures (Figs. S1, S2, S3, S4) for the
pure elliptical-polarization 6D helium HHG Physical Review Letters manuscript.

Adheres strictly to the same print-legible, curve-first visual grammar as Main Text Figs. 1-4:
  - Compact 10.0 in wide canvases (Figs. S1, S2, S4) and 6.6 in wide canvas (Fig. S3) with large fonts.
  - Zero subplot titles, zero interior text boxes or callout arrows, zero trailing 'x' suffixes.
  - One standardized light rounded external legend box style (fancybox=True, >= 10.0 pt) across all panels.
  - Exact 0.00 pt horizontal and vertical panel-letter and axes alignment.

Owned outputs:
  - paper/figures/figS1_gauge_and_nyquist.{pdf,png}
  - paper/figures/figS2_mainelliptical_diagnostics.{pdf,png}
  - paper/figures/figS3_semiclassical_yields.{pdf,png}
  - paper/figures/figS4_convergence_stokes_overlay.{pdf,png}
"""
import argparse
import json
import math
import os
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.legend_handler import HandlerTuple
from matplotlib.patches import Patch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(ROOT, "paper", "figures")
DEFAULT_DATA_ROOT = "/home/marcelo-group/Desktop/he2e-iii-entanglement/results/lineshine_real"
DEEP_DIAG_JSON = os.path.join(ROOT, "results", "zerg_audit", "p2_deep_diagnostics.json")
OVERLAY_JSON = os.path.join(ROOT, "results", "zerg_audit", "experimentalist_overlay_selftest.json")

HA_EV = 27.211386245988
OMEGA_400 = 0.1139083788875
E0_400 = 0.160141
UP_EV = (E0_400 ** 2) / (4.0 * OMEGA_400 ** 2) * HA_EV
CUTOFF_SER_EV = 24.58739 + 3.17 * UP_EV   # 67.21 eV
CUTOFF_HEP_EV = 54.42277 + 3.17 * UP_EV   # 97.05 eV

LEGEND_STYLE = dict(
    frameon=True,
    facecolor="#f8fafc",
    edgecolor="#cbd5e1",
    framealpha=0.96,
    fancybox=True,
)


def configure_style():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["STIXGeneral", "Nimbus Roman", "Liberation Serif", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.labelsize": 13.0,
        "axes.titlesize": 13.0,
        "xtick.labelsize": 11.2,
        "ytick.labelsize": 11.2,
        "legend.fontsize": 10.0,
        "axes.linewidth": 1.0,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.major.size": 4.8,
        "ytick.major.size": 4.8,
        "xtick.minor.size": 2.6,
        "ytick.minor.size": 2.6,
        "xtick.major.width": 0.95,
        "ytick.major.width": 0.95,
        "xtick.minor.width": 0.70,
        "ytick.minor.width": 0.70,
        "lines.linewidth": 1.85,
        "savefig.pad_inches": 0.0,
    })


def load_csv(path):
    with open(path, "r") as f:
        hdr = f.readline().strip().split(",")
    arr = np.loadtxt(path, delimiter=",", skiprows=1, dtype=float)
    return {k: arr[:, i] for i, k in enumerate(hdr)}


def spectrum_xy(d, colx="acc_x", coly="acc_y"):
    t = d["t"]
    dt = float(t[1] - t[0])
    w = np.hanning(len(t))
    nfft = 1 << (len(t) - 1).bit_length()
    ax = (d[colx] - np.mean(d[colx])) * w
    Ax = np.fft.rfft(ax, n=nfft) * dt
    if coly is not None:
        ay = (d[coly] - np.mean(d[coly])) * w
        Ay = np.fft.rfft(ay, n=nfft) * dt
        S0 = np.abs(Ax) ** 2 + np.abs(Ay) ** 2
    else:
        S0 = np.abs(Ax) ** 2
    om = 2.0 * math.pi * np.fft.rfftfreq(nfft, d=dt)
    return om * HA_EV, S0, om


def make_figS1_gauge_and_nyquist(data_root):
    """
    Fig. S1 (10.0 x 8.80 in, 2x2 multipanel, 0.00 pt aligned, 10.0 pt rounded legends):
      (a) 6D Length gauge vs Velocity gauge at eps=0.00 and eps=0.20 (112ch)
      (b) Centrifugal Nyquist time-step stability lock (52ch dt=0.010 vs 0.005, 27ch, 88ch)
      (c) Angular basis-sensitivity check: 112ch (l_max=3) vs 293ch (l_max=4) at eps=0, 0.20
      (d) Ehrenfest dipole acceleration vs Omega^4 dipole-length spectrum (eps=0.20)
    """
    fig = plt.figure(figsize=(10.0, 8.80))

    ax_a = fig.add_axes([0.095, 0.560, 0.385, 0.285])
    ax_b = fig.add_axes([0.580, 0.560, 0.385, 0.285])
    ax_c = fig.add_axes([0.095, 0.082, 0.385, 0.285])
    ax_d = fig.add_axes([0.580, 0.082, 0.385, 0.285])

    dir_lg = os.path.join(data_root, "6d_ellip_112ch_I090")
    dir_vg = os.path.join(data_root, "6d_ellip_vel_112ch_I090")
    dir_293 = os.path.join(data_root, "6d_ellip_vel_293ch_I090")
    dir_lz = os.path.join(data_root, "6d_vel_verdict_linz")

    d_vg0 = load_csv(os.path.join(dir_vg, "he6d_vel_112ch_I090_full_eps000.csv"))
    d_vg2 = load_csv(os.path.join(dir_vg, "he6d_vel_112ch_I090_full_eps020.csv"))
    d_lg0 = load_csv(os.path.join(dir_lg, "he6d_112ch_I090_full_eps000.csv"))
    d_lg2 = load_csv(os.path.join(dir_lg, "he6d_112ch_I090_full_eps020.csv"))
    d_293_0 = load_csv(os.path.join(dir_293, "he6d_vel_293ch_I090_full_eps000.csv"))
    d_293_2 = load_csv(os.path.join(dir_293, "he6d_vel_293ch_I090_full_eps020.csv"))

    ev_vg0, s_vg0, _ = spectrum_xy(d_vg0)
    ev_vg2, s_vg2, _ = spectrum_xy(d_vg2)
    ev_lg0, s_lg0, _ = spectrum_xy(d_lg0)
    ev_lg2, s_lg2, _ = spectrum_xy(d_lg2)
    ev_293_0, s_293_0, _ = spectrum_xy(d_293_0)
    ev_293_2, s_293_2, om_293 = spectrum_xy(d_293_2)

    ref_vg = float(np.max(s_vg0[(ev_vg0 >= 15.0) & (ev_vg0 <= 80.0)]))

    def style_spec_ax(ax, xlim=(15.0, 220.0), ylim=(1e-19, 20.0)):
        ax.axvspan(50.0, 75.0, color="#e0f2fe", alpha=0.75, zorder=0, lw=0)
        ax.axvspan(100.0, 155.0, color="#f3e8ff", alpha=0.68, zorder=0, lw=0)
        ax.axvline(CUTOFF_SER_EV, color="#0369a1", ls="--", lw=1.1, zorder=1.5, alpha=0.85)
        ax.axvline(CUTOFF_HEP_EV, color="#475569", ls="-.", lw=1.1, zorder=1.5, alpha=0.85)
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.xaxis.set_major_locator(mticker.MultipleLocator(40))
        ax.xaxis.set_minor_locator(mticker.MultipleLocator(10))
        ax.set_yticks([1e-18, 1e-15, 1e-12, 1e-9, 1e-6, 1e-3, 1e0])
        ax.tick_params(top=True, right=True, which="both")
        ax.grid(True, which="major", ls=":", lw=0.6, color="#cbd5e1", alpha=0.75)

    # ---- Panel (a) ----
    m = (ev_vg0 >= 15.0) & (ev_vg0 <= 220.0)
    ax_a.semilogy(ev_lg2[m], np.maximum(s_lg2[m] / ref_vg, 1e-21), color="#dc2626", lw=1.45, alpha=0.92,
                  zorder=5, label=r"Length ($\varepsilon=0.20$)")
    ax_a.semilogy(ev_lg0[m], np.maximum(s_lg0[m] / ref_vg, 1e-21), color="#d97706", ls="--", lw=1.35, alpha=0.90,
                  zorder=4, label=r"Length ($\varepsilon=0.00$)")
    ax_a.semilogy(ev_vg0[m], np.maximum(s_vg0[m] / ref_vg, 1e-21), color="#1e1b4b", lw=1.55, alpha=0.95,
                  zorder=6, label=r"Velocity ($\varepsilon=0.00$)")
    ax_a.semilogy(ev_vg2[m], np.maximum(s_vg2[m] / ref_vg, 1e-21), color="#0d9488", lw=1.45, alpha=0.95,
                  zorder=7, label=r"Velocity ($\varepsilon=0.20$)")
    style_spec_ax(ax_a)
    ax_a.set_xlabel(r"Photon energy $\hbar\Omega$ (eV)", labelpad=3.5)
    ax_a.set_ylabel(r"Normalized HHG power $S_0$", labelpad=4.0)
    leg_a = ax_a.legend(
        loc="lower left", bbox_to_anchor=(0.0, 1.045, 1.0, 0.25), mode="expand",
        ncol=2, fontsize=10.0, handlelength=1.45, handletextpad=0.30,
        columnspacing=0.45, borderpad=0.30, labelspacing=0.20, **LEGEND_STYLE,
    )
    leg_a.get_frame().set_linewidth(0.85)

    # ---- Panel (b) ----
    d_25 = load_csv(os.path.join(dir_lz, "he3d_vel_25ch_Nr512_I090.csv"))
    d_52a = load_csv(os.path.join(dir_lz, "he3d_vel_52ch_Nr512_I090.csv"))
    d_52b = load_csv(os.path.join(dir_lz, "he3d_vel_52ch_Nr512_dt005_I090.csv"))
    d_88 = load_csv(os.path.join(dir_lz, "he3d_vel_88ch_Nr512_I090.csv"))

    ev_25, s_25, _ = spectrum_xy(d_25, "acc_z", None)
    ev_52a, s_52a, _ = spectrum_xy(d_52a, "acc_z", None)
    ev_52b, s_52b, _ = spectrum_xy(d_52b, "acc_z", None)
    ev_88, s_88, _ = spectrum_xy(d_88, "acc_z", None)
    ref_52 = float(np.max(s_52b[(ev_52b >= 15.0) & (ev_52b <= 80.0)]))

    mb = (ev_52b >= 15.0) & (ev_52b <= 220.0)
    l_b = [
        ax_b.semilogy(ev_88[mb], np.maximum(s_88[mb] / ref_52, 1e-21), color="#94a3b8", ls=":", lw=1.35, zorder=3)[0],
        ax_b.semilogy(ev_52a[mb], np.maximum(s_52a[mb] / ref_52, 1e-21), color="#dc2626", ls="--", lw=1.40, zorder=4)[0],
        ax_b.semilogy(ev_25[mb], np.maximum(s_25[mb] / ref_52, 1e-21), color="#0284c7", lw=1.45, zorder=5)[0],
        ax_b.semilogy(ev_52b[mb], np.maximum(s_52b[mb] / ref_52, 1e-21), color="#1e1b4b", lw=1.55, zorder=6)[0],
    ]
    l_b_txt = [
        r"$l_{\max}\!=\!5,\,\Delta t\!=\!0.01$ ($>\!\pi$)",
        r"$l_{\max}\!=\!4,\,\Delta t\!=\!0.01$ ($>\!\pi$)",
        r"$l_{\max}\!=\!3,\,\Delta t\!=\!0.01$ ($<\!\pi$)",
        r"$l_{\max}\!=\!4,\,\Delta t\!=\!0.005$ ($<\!\pi$)",
    ]
    style_spec_ax(ax_b)
    ax_b.set_xlabel(r"Photon energy $\hbar\Omega$ (eV)", labelpad=3.5)
    ax_b.set_ylabel(r"Normalized HHG power $S_0$", labelpad=4.0)
    leg_b = ax_b.legend(
        l_b, l_b_txt,
        loc="lower left", bbox_to_anchor=(0.0, 1.045, 1.0, 0.25), mode="expand",
        ncol=2, fontsize=10.0, handlelength=1.20, handletextpad=0.25,
        columnspacing=0.35, borderpad=0.28, labelspacing=0.20, **LEGEND_STYLE,
    )
    leg_b.get_frame().set_linewidth(0.85)

    # ---- Panel (c) ----
    ref_293 = float(np.max(s_293_0[(ev_293_0 >= 15.0) & (ev_293_0 <= 80.0)]))
    ax_c.semilogy(ev_vg0[m], np.maximum(s_vg0[m] / ref_vg, 1e-21), color="#1e1b4b", lw=1.45, alpha=0.88,
                  zorder=4, label=r"112-ch ($\varepsilon=0.00$)")
    ax_c.semilogy(ev_293_0[m], np.maximum(s_293_0[m] / ref_293, 1e-21), color="#7c3aed", ls="--", lw=1.40,
                  zorder=5, label=r"293-ch ($\varepsilon=0.00$)")
    ax_c.semilogy(ev_vg2[m], np.maximum(s_vg2[m] / ref_vg, 1e-21), color="#0d9488", lw=1.45, alpha=0.92,
                  zorder=6, label=r"112-ch ($\varepsilon=0.20$)")
    ax_c.semilogy(ev_293_2[m], np.maximum(s_293_2[m] / ref_293, 1e-21), color="#c2410c", ls="--", lw=1.45,
                  zorder=7, label=r"293-ch ($\varepsilon=0.20$)")
    style_spec_ax(ax_c)
    ax_c.set_xlabel(r"Photon energy $\hbar\Omega$ (eV)", labelpad=3.5)
    ax_c.set_ylabel(r"Normalized HHG power $S_0$", labelpad=4.0)
    leg_c = ax_c.legend(
        loc="lower left", bbox_to_anchor=(0.0, 1.045, 1.0, 0.25), mode="expand",
        ncol=2, fontsize=10.0, handlelength=1.45, handletextpad=0.30,
        columnspacing=0.45, borderpad=0.30, labelspacing=0.20, **LEGEND_STYLE,
    )
    leg_c.get_frame().set_linewidth(0.85)

    # ---- Panel (d) ----
    t = d_293_2["t"]
    dt = float(t[1] - t[0])
    w = np.hanning(len(t))
    nfft = 1 << (len(t) - 1).bit_length()
    Dx = -(om_293 ** 2) * np.fft.rfft((d_293_2["dip_x"] - np.mean(d_293_2["dip_x"])) * w, n=nfft) * dt
    Dy = -(om_293 ** 2) * np.fft.rfft((d_293_2["dip_y"] - np.mean(d_293_2["dip_y"])) * w, n=nfft) * dt
    s_dip_293_2 = np.abs(Dx) ** 2 + np.abs(Dy) ** 2

    t0 = d_vg2["t"]
    dt0 = float(t0[1] - t0[0])
    w0 = np.hanning(len(t0))
    nfft0 = 1 << (len(t0) - 1).bit_length()
    om0 = 2.0 * math.pi * np.fft.rfftfreq(nfft0, d=dt0)
    Dx0 = -(om0 ** 2) * np.fft.rfft((d_vg2["dip_x"] - np.mean(d_vg2["dip_x"])) * w0, n=nfft0) * dt0
    Dy0 = -(om0 ** 2) * np.fft.rfft((d_vg2["dip_y"] - np.mean(d_vg2["dip_y"])) * w0, n=nfft0) * dt0
    s_dip_112_2 = np.abs(Dx0) ** 2 + np.abs(Dy0) ** 2

    ax_d.semilogy(ev_vg2[m], np.maximum(s_dip_112_2[m] / ref_vg, 1e-21), color="#94a3b8", ls=":", lw=1.40,
                  zorder=3, label=r"112-ch $\Omega^4|\tilde{\mathbf{d}}|^2$")
    ax_d.semilogy(ev_293_2[m], np.maximum(s_dip_293_2[m] / ref_293, 1e-21), color="#d97706", ls="--", lw=1.45,
                  zorder=4, label=r"293-ch $\Omega^4|\tilde{\mathbf{d}}|^2$")
    ax_d.semilogy(ev_vg2[m], np.maximum(s_vg2[m] / ref_vg, 1e-21), color="#0d9488", lw=1.45,
                  zorder=5, label=r"112-ch $|\tilde{\mathbf{a}}|^2$")
    ax_d.semilogy(ev_293_2[m], np.maximum(s_293_2[m] / ref_293, 1e-21), color="#1e1b4b", lw=1.55,
                  zorder=6, label=r"293-ch $|\tilde{\mathbf{a}}|^2$")
    style_spec_ax(ax_d)
    ax_d.set_xlabel(r"Photon energy $\hbar\Omega$ (eV)", labelpad=3.5)
    ax_d.set_ylabel(r"Normalized HHG power $S_0$", labelpad=4.0)
    leg_d = ax_d.legend(
        loc="lower left", bbox_to_anchor=(0.0, 1.045, 1.0, 0.25), mode="expand",
        ncol=2, fontsize=10.0, handlelength=1.45, handletextpad=0.30,
        columnspacing=0.45, borderpad=0.30, labelspacing=0.20, **LEGEND_STYLE,
    )
    leg_d.get_frame().set_linewidth(0.85)

    fig.text(0.018, 0.968, "(a)", fontsize=15.0, fontweight="bold", va="top", ha="left")
    fig.text(0.503, 0.968, "(b)", fontsize=15.0, fontweight="bold", va="top", ha="left")
    fig.text(0.018, 0.490, "(c)", fontsize=15.0, fontweight="bold", va="top", ha="left")
    fig.text(0.503, 0.490, "(d)", fontsize=15.0, fontweight="bold", va="top", ha="left")

    pdf_path = os.path.join(OUT_DIR, "figS1_gauge_and_nyquist.pdf")
    png_path = os.path.join(OUT_DIR, "figS1_gauge_and_nyquist.png")
    fig.savefig(pdf_path)
    fig.savefig(png_path, dpi=220)
    plt.close(fig)
    return pdf_path


def make_figS2_mainelliptical_diagnostics(data_root):
    """
    Fig. S2 (10.0 x 8.80 in, 2x2 multipanel, 0.00 pt aligned, 10.0 pt rounded legends):
      (a) log10 R_q(eps) heatmap + half-width eps_1/2(q) + SNR<10 hatched floor mask
          with unified odd/even < 0.4 dip classification ({H31, H37, H41}).
      (b) Curvature beta_q: 112ch Full (fit & secant), same-basis 112ch K_max=0, 293ch check
      (c) Complex linear transverse response |chi_bar_q| (eps=0.05 & Richardson eps->0) & phase
      (d) Signed Stokes circularity S_3/S_0 at eps=0.20 (112ch Full, 112ch K_max=0, 293ch)
    """
    audit_path = os.path.join(ROOT, "results", "marcelo_mainelliptical_audit.json")
    if not os.path.exists(audit_path):
        audit_path = os.path.join(data_root, "marcelo_mainelliptical_audit.json")
    audit = json.load(open(audit_path))
    meta = audit["meta"]
    fp = meta["cutoffs_8cycle_finite_pulse"]
    qc_he = meta["cutoffs_cw"]["qc_He_SER"]
    qc_hep = meta["cutoffs_cw"]["qc_Hep_SER"]
    qc_12 = fp["qc_12"]
    qc_13 = fp["qc_13"]

    q_list = sorted(int(k) for k in audit["harmonics"].keys())
    q_arr = np.array(q_list, dtype=float)
    eps_arr = np.linspace(0.0, 0.50, 11)

    fig = plt.figure(figsize=(10.0, 8.80))
    ax_a = fig.add_axes([0.088, 0.560, 0.340, 0.285])
    cax = fig.add_axes([0.436, 0.560, 0.016, 0.285])
    ax_b = fig.add_axes([0.590, 0.560, 0.380, 0.285])
    ax_c = fig.add_axes([0.088, 0.082, 0.340, 0.285])
    ax_d = fig.add_axes([0.590, 0.082, 0.380, 0.285])

    # Unified dip threshold: odd-to-even contrast < 0.4 -> {H31, H37, H41} in BOTH Hann and sin^4!
    is_dip_a = np.array([audit["harmonics"][str(q)]["odd_even_112_eps000"] < 0.4 for q in q_list], dtype=bool)

    # ---- Panel (a) ----
    logR = np.zeros((len(eps_arr), len(q_list)))
    snr_mat = np.zeros((len(eps_arr), len(q_list)))
    for iq, q in enumerate(q_list):
        h = audit["harmonics"][str(q)]
        logR[:, iq] = np.log10(np.maximum(np.array(h["R_112"]), 1e-12))
        snr_mat[:, iq] = np.array(h["SNR_112_by_eps"])

    q_edges = np.arange(q_list[0] - 1.0, q_list[-1] + 2.0, 2.0)
    e_edges = np.linspace(-0.025, 0.525, len(eps_arr) + 1)
    logR_masked = np.ma.masked_where(snr_mat < 10.0, logR)

    cmap = plt.cm.magma.copy()
    cmap.set_bad(color="#e2e8f0")
    pcm = ax_a.pcolormesh(q_edges, e_edges, logR_masked, cmap=cmap, vmin=-4.5, vmax=0.15, shading="flat")

    for ie in range(len(eps_arr)):
        for iq in range(len(q_list)):
            if snr_mat[ie, iq] < 10.0:
                ax_a.fill_between(
                    [q_edges[iq], q_edges[iq + 1]], e_edges[ie], e_edges[ie + 1],
                    facecolor="#e2e8f0", edgecolor="#475569", hatch="///", lw=0.4, zorder=4,
                )

    eh_vals = np.array([audit["harmonics"][str(q)]["eps_half_112"] for q in q_list], dtype=float)
    h_eh, = ax_a.plot(q_arr[~is_dip_a], eh_vals[~is_dip_a], "o-", color="#38bdf8", mfc="#0284c7", mec="white",
                      mew=1.0, lw=2.0, ms=5.4, zorder=6, label=r"Half-width $\varepsilon_{1/2}$")
    ax_a.plot(q_arr[is_dip_a], eh_vals[is_dip_a], "o", color="#38bdf8", mfc="white", mec="#0284c7",
              mew=1.3, ms=5.2, zorder=6.2)

    ax_a.axvline(qc_he, color="white", ls=":", lw=1.2, alpha=0.90)
    ax_a.axvline(qc_hep, color="white", ls=":", lw=1.2, alpha=0.90)
    h_12 = ax_a.axvline(qc_12, color="#fde047", ls="--", lw=1.45, alpha=0.95,
                        label=rf"$1+2$ (${qc_12:.1f}\omega$)")
    h_13 = ax_a.axvline(qc_13, color="#fb7185", ls="-.", lw=1.45, alpha=0.95,
                        label=rf"$1+3$ (${qc_13:.1f}\omega$)")
    h_mask = Patch(facecolor="#e2e8f0", edgecolor="#475569", hatch="///", label=r"SNR $< 10$")

    cb = fig.colorbar(pcm, cax=cax)
    cb.set_label(r"$\log_{10} R_q(\varepsilon)$", fontsize=12.5, labelpad=3.0)
    cb.ax.tick_params(labelsize=11.0)

    ax_a.set_xlim(q_edges[0], q_edges[-1])
    ax_a.set_ylim(0.0, 0.50)
    ax_a.set_xticks([15, 25, 35, 45])
    ax_a.set_xlabel(r"Harmonic order $q$", labelpad=3.5)
    ax_a.set_ylabel(r"Driving ellipticity $\varepsilon$", labelpad=4.0)
    ax_a.tick_params(top=True, right=False)

    leg_a = ax_a.legend(
        handles=[h_eh, h_12, h_mask, h_13],
        loc="lower left", bbox_to_anchor=(0.0, 1.045, 1.08, 0.25), mode="expand",
        ncol=2, fontsize=10.0, handlelength=1.40, handletextpad=0.28,
        columnspacing=0.40, borderpad=0.28, labelspacing=0.20, **LEGEND_STYLE,
    )
    leg_a.get_frame().set_linewidth(0.85)

    def add_guides(ax):
        ax.axvspan(qc_hep, qc_12, color="#fef9c3", alpha=0.42, zorder=0, lw=0)
        ax.axvspan(qc_12, qc_13, color="#ffedd5", alpha=0.52, zorder=0, lw=0)
        ax.axvspan(qc_13, 52.5, color="#f1f5f9", alpha=0.65, zorder=0, lw=0)
        ax.axvline(qc_he, color="#475569", ls=":", lw=1.15, zorder=1)
        ax.axvline(qc_hep, color="#7c3aed", ls=":", lw=1.20, zorder=1)
        ax.axvline(qc_12, color="#d97706", ls="--", lw=1.35, zorder=1)
        ax.axvline(qc_13, color="#dc2626", ls="-.", lw=1.35, zorder=1)

    # ---- Panel (b) ----
    add_guides(ax_b)
    b112_sec = [audit["harmonics"][str(q)]["beta_112_2pt_020"] for q in q_list]
    b112_fit = [audit["harmonics"][str(q)]["beta_112_fits"]["lin_015"] for q in q_list]
    bk0_sec = [audit["harmonics"][str(q)]["beta_k0_2pt_020"] for q in q_list]
    b293_sec = [audit["harmonics"][str(q)]["beta_293_2pt_020"] for q in q_list]

    ax_b.axhline(0.0, color="#64748b", ls=":", lw=0.9)
    ax_b.plot(q_arr, b112_fit, ":", color="#0284c7", lw=1.6, zorder=3,
              label=r"112-ch ($\varepsilon\leq 0.15$)")
    ax_b.plot(q_arr, b112_sec, "s-", color="#0369a1", lw=1.9, ms=5.0, zorder=5,
              label=r"112-ch ($\varepsilon=0.20$)")
    ax_b.plot(q_arr, bk0_sec, "^-", color="#059669", lw=1.65, ms=5.2, zorder=4,
              label=r"112-ch $K_{\max}=0$")
    ax_b.plot(q_arr, b293_sec, "o--", color="#c2410c", lw=1.65, ms=5.0, zorder=4,
              label=r"293-ch ($l_{\max}=4$)")

    dip_qs = [q for q, dflag in zip(q_list, is_dip_a) if dflag]
    if dip_qs:
        ax_b.plot(dip_qs, [-24.0] * len(dip_qs), "d", mfc="white", mec="#334155", ms=5.4, mew=1.25, zorder=6)

    ax_b.set_xlim(12.0, 52.5)
    ax_b.set_ylim(-30.0, 175.0)
    ax_b.set_xlabel(r"Harmonic order $q$", labelpad=3.5)
    ax_b.set_ylabel(r"Curvature $\beta_q$", labelpad=4.0)
    ax_b.xaxis.set_major_locator(mticker.MultipleLocator(10))
    ax_b.xaxis.set_minor_locator(mticker.MultipleLocator(2))
    ax_b.tick_params(top=True, right=True, which="both")
    ax_b.grid(True, which="major", ls=":", lw=0.6, color="#cbd5e1", alpha=0.75)
    leg_b = ax_b.legend(
        loc="lower left", bbox_to_anchor=(0.0, 1.045, 1.0, 0.25), mode="expand",
        ncol=2, fontsize=10.0, handlelength=1.40, handletextpad=0.28,
        columnspacing=0.40, borderpad=0.28, labelspacing=0.20, **LEGEND_STYLE,
    )
    leg_b.get_frame().set_linewidth(0.85)

    # ---- Panel (c) ----
    add_guides(ax_c)
    chi_abs = [audit["harmonics"][str(q)]["chi_005"]["abs"] for q in q_list]
    chi_rich = [audit["harmonics"][str(q)]["chi_richardson_0"]["abs"] for q in q_list]
    chi_arg = [audit["harmonics"][str(q)]["chi_005"]["arg_deg"] for q in q_list]

    h_c1, = ax_c.plot(q_arr, chi_abs, "o-", color="#0369a1", lw=1.95, ms=5.4, zorder=5,
                      label=r"$|\overline{\chi}_q|$ ($\varepsilon=0.05$)")
    h_c2, = ax_c.plot(q_arr, chi_rich, "x--", color="#38bdf8", lw=1.35, ms=5.6, mew=1.4, zorder=4,
                      label=r"Rich. ($\varepsilon\to 0$)")
    ax_c.set_xlim(12.0, 52.5)
    ax_c.set_ylim(0.0, 8.2)
    ax_c.set_xlabel(r"Harmonic order $q$", labelpad=3.5)
    ax_c.set_ylabel(r"Linear response $|\overline{\chi}_q|$", color="#0369a1", labelpad=4.0)
    ax_c.tick_params(axis="y", colors="#0369a1")
    ax_c.xaxis.set_major_locator(mticker.MultipleLocator(10))
    ax_c.xaxis.set_minor_locator(mticker.MultipleLocator(2))
    ax_c.tick_params(top=True, which="both")
    ax_c.grid(True, which="major", ls=":", lw=0.6, color="#cbd5e1", alpha=0.75)

    ax_c2 = ax_c.twinx()
    ax_c2.axhline(0.0, color="#b91c1c", ls=":", lw=0.9, alpha=0.65)
    h_c3, = ax_c2.plot(q_arr, chi_arg, "d-", color="#b91c1c", lw=1.45, ms=4.8, zorder=4,
                       label=r"$\arg(\overline{\chi}_q)$ (right)")
    ax_c2.set_ylim(-200.0, 220.0)
    ax_c2.set_yticks([-180, -90, 0, 90, 180])
    ax_c2.set_ylabel(r"Phase $\arg(\overline{\chi}_q)$ (deg)", color="#b91c1c", labelpad=3.5)
    ax_c2.tick_params(axis="y", colors="#b91c1c")

    leg_c = ax_c.legend(
        handles=[h_c1, h_c3, h_c2],
        loc="lower left", bbox_to_anchor=(0.0, 1.045, 1.08, 0.25), mode="expand",
        ncol=2, fontsize=10.0, handlelength=1.40, handletextpad=0.28,
        columnspacing=0.40, borderpad=0.28, labelspacing=0.20, **LEGEND_STYLE,
    )
    leg_c.get_frame().set_linewidth(0.85)

    # ---- Panel (d) ----
    add_guides(ax_d)
    s3_112 = [audit["harmonics"][str(q)]["S3_S0_eps020_112"] for q in q_list]
    s3_k0 = [audit["harmonics"][str(q)]["S3_S0_eps020_k0"] for q in q_list]
    s3_293 = [audit["harmonics"][str(q)]["S3_S0_eps020_293"] for q in q_list]
    drv = meta["driver_S3_S0_theory"]

    ax_d.axhline(0.0, color="#475569", lw=0.95)
    ax_d.axhline(drv, color="#475569", ls=":", lw=1.25, label=rf"Driver (+{drv:.3f})")
    ax_d.plot(q_arr, s3_112, "s-", color="#0369a1", lw=1.9, ms=5.0, zorder=5,
              label=r"112-ch Full")
    ax_d.plot(q_arr, s3_k0, "^-", color="#059669", lw=1.65, ms=5.2, zorder=4,
              label=r"112-ch $K_{\max}=0$")
    ax_d.plot(q_arr, s3_293, "o--", color="#c2410c", lw=1.65, ms=5.0, zorder=4,
              label=r"293-ch ($l_{\max}=4$)")

    ax_d.set_xlim(12.0, 52.5)
    ax_d.set_ylim(-1.12, 1.12)
    ax_d.set_yticks([-1.0, -0.5, 0.0, 0.5, 1.0])
    ax_d.set_xlabel(r"Harmonic order $q$", labelpad=3.5)
    ax_d.set_ylabel(r"Circularity $S_3/S_0$", labelpad=4.0)
    ax_d.xaxis.set_major_locator(mticker.MultipleLocator(10))
    ax_d.xaxis.set_minor_locator(mticker.MultipleLocator(2))
    ax_d.tick_params(top=True, right=True, which="both")
    ax_d.grid(True, which="major", ls=":", lw=0.6, color="#cbd5e1", alpha=0.75)
    leg_d = ax_d.legend(
        loc="lower left", bbox_to_anchor=(0.0, 1.045, 1.0, 0.25), mode="expand",
        ncol=2, fontsize=10.0, handlelength=1.40, handletextpad=0.28,
        columnspacing=0.40, borderpad=0.28, labelspacing=0.20, **LEGEND_STYLE,
    )
    leg_d.get_frame().set_linewidth(0.85)

    fig.text(0.015, 0.968, "(a)", fontsize=15.0, fontweight="bold", va="top", ha="left")
    fig.text(0.515, 0.968, "(b)", fontsize=15.0, fontweight="bold", va="top", ha="left")
    fig.text(0.015, 0.490, "(c)", fontsize=15.0, fontweight="bold", va="top", ha="left")
    fig.text(0.515, 0.490, "(d)", fontsize=15.0, fontweight="bold", va="top", ha="left")

    pdf_path = os.path.join(OUT_DIR, "figS2_mainelliptical_diagnostics.pdf")
    png_path = os.path.join(OUT_DIR, "figS2_mainelliptical_diagnostics.png")
    fig.savefig(pdf_path)
    fig.savefig(png_path, dpi=220)
    plt.close(fig)
    return pdf_path


def make_figS3_semiclassical_yields():
    """
    Fig. S3 (6.80 x 5.20 in, single crisp panel, 10.0 pt rounded legend):
      Normalized ellipticity yield curves from the 2D semiclassical model and exact
      complex-time 2e-SFA compared against [Y_SER]^2 and full-6D TDSE harmonics.
    """
    sc = json.load(open(os.path.join(ROOT, "results", "semiclassical_2e_ellip_predictions.json")))
    prl = json.load(open(os.path.join(OUT_DIR, "prl_metrics_summary.json")))

    eps = np.array([r["eps"] for r in sc["ser"]])
    y_ser_sc = np.array([r["ser_rel_yield"] for r in sc["ser"]])
    y_c2_nov = np.array([r["c2_nov"]["rel_yield"] for r in sc["der"]])
    y_c2_vee = np.array([r["c2_vee"]["rel_yield"] for r in sc["der"]])
    y_c3_vee = np.array([r["c3_vee"]["rel_yield"] for r in sc["der"]])
    y_c1_nov = np.array([r["c1_nov"]["rel_yield"] for r in sc["der"]])
    y_c1_vee = np.array([r["c1_vee"]["rel_yield"] for r in sc["der"]])

    ht_map = {h["harmonic"]: h["rel_yields"] for h in prl["harmonic_table"]}
    e6 = np.array(sorted(float(k) for k in ht_map[21].keys()))
    y6_21 = np.array([ht_map[21][f"{e:.2f}"] for e in e6])
    y6_35 = np.array([ht_map[35][f"{e:.2f}"] for e in e6])
    y6_43 = np.array([ht_map[43][f"{e:.2f}"] for e in e6])
    y6_45 = np.array([ht_map[45][f"{e:.2f}"] for e in e6])
    alpha_ser = prl["cooperative_law_metrics"]["alpha_SER_mean_H17_H23"]

    fig = plt.figure(figsize=(6.80, 4.90))
    ax = fig.add_axes([0.140, 0.130, 0.825, 0.565])

    e_dense = np.linspace(0.0, 0.51, 200)
    h_sc1, = ax.semilogy(eps, y_ser_sc, "-", color="#0284c7", lw=2.1)
    h_2e, = ax.semilogy(e_dense, np.exp(-2.0 * alpha_ser * e_dense ** 2), "--", color="#111827", lw=2.1)
    h_c2n, = ax.semilogy(eps, y_c2_nov, ":", color="#0d9488", lw=2.0)
    h_c2v, = ax.semilogy(eps, y_c2_vee, "-.", color="#059669", lw=2.2)
    h_c3v, = ax.semilogy(eps, y_c3_vee, "--", color="#7c3aed", lw=2.15)
    h_c1n, = ax.semilogy(eps, y_c1_nov, ":", color="#d97706", lw=1.95)
    h_c1v, = ax.semilogy(eps, y_c1_vee, "-", color="#dc2626", lw=1.95)

    h_6ser, = ax.semilogy(e6, y6_21, "o", color="#0284c7", mfc="white", mew=1.5, ms=5.8, zorder=6)
    h_6d35, = ax.semilogy(e6, y6_35, "^", color="#7c3aed", mfc="white", mew=1.3, ms=5.0, zorder=6.1)
    h_6d43, = ax.semilogy(e6, y6_43, "s", color="#7c3aed", mfc="white", mew=1.3, ms=5.0, zorder=6.2)
    h_6d45, = ax.semilogy(e6, y6_45, "D", color="#be185d", ms=5.4, zorder=6.5)

    ax.set_xlim(-0.015, 0.515)
    ax.set_ylim(1e-7, 2.5)
    ax.set_xlabel(r"Driving ellipticity $\varepsilon$", labelpad=4.0)
    ax.set_ylabel(r"Normalized yield $Y(\varepsilon)/Y(0)$", labelpad=4.5)
    ax.xaxis.set_major_locator(mticker.MultipleLocator(0.1))
    ax.xaxis.set_minor_locator(mticker.MultipleLocator(0.05))
    ax.set_yticks([1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1e0])
    ax.tick_params(top=True, right=True, which="both")
    ax.grid(True, which="major", ls=":", lw=0.6, color="#cbd5e1", alpha=0.75)

    leg_handles = [
        h_sc1, h_2e, h_c2n, h_c2v, h_c3v, h_c1n, h_c1v, h_6ser, (h_6d35, h_6d43, h_6d45),
    ]
    leg_labels = [
        r"SC 1e SER ($\alpha=29.8$)",
        r"2e law $[Y_{\mathrm{SER}}]^2$ ($61.5$)",
        r"SC $1+2$ ($V_{ee}=0$, $72.1$)",
        r"SC $1+2$ ($V_{ee}=1$, $73.0$)",
        r"SC $1+3$ ($V_{ee}=1$, $84.1$)",
        r"SC $1+1$ ($V_{ee}=0$, $86.3$)",
        r"SC $1+1$ ($V_{ee}=1$, $93.3$)",
        r"6D TDSE SER (H21)",
        r"6D TDSE DER (H35, 43, 45)",
    ]
    leg = ax.legend(
        leg_handles, leg_labels,
        handler_map={tuple: HandlerTuple(ndivide=None, pad=0.25)},
        loc="lower left", bbox_to_anchor=(0.0, 1.035, 1.0, 0.34), mode="expand",
        ncol=2, fontsize=10.0, handlelength=1.70, handletextpad=0.32,
        columnspacing=0.45, borderpad=0.30, labelspacing=0.20, **LEGEND_STYLE,
    )
    leg.get_frame().set_linewidth(0.85)

    pdf_path = os.path.join(OUT_DIR, "figS3_semiclassical_yields.pdf")
    png_path = os.path.join(OUT_DIR, "figS3_semiclassical_yields.png")
    fig.savefig(pdf_path)
    fig.savefig(png_path, dpi=220)
    plt.close(fig)
    return pdf_path


def make_figS4_convergence_stokes_overlay():
    """
    Fig. S4 (10.0 x 8.80 in, 2x2 multipanel, 0.00 pt aligned, 10.0 pt rounded legends):
      (a) Matched 8-cycle 3D SAE velocity-gauge l_max convergence ladder (beta at eps=0.20)
          reproducing the exact 6D 293-ch (l_max=4) SER overshoot and H19 dip.
      (b) 3D SAE velocity-gauge circularity S_3/S_0 convergence across l_max = 3..31,
          reproducing the l_max=4 H19 sign flip and converging to +0.16..+0.18.
      (c) Band-integrated Stokes net circularity S_3^band/S_0^band across SER & DER bands
          at eps=0.20 (showing 0.7% basis invariance in DER 100-155 eV & 6.5-7.5x k>=1 drop).
      (d) Intensity scaling (0.90 -> 2.25e15 W/cm^2) & 3D confocal Gaussian focal-volume
          averaging of half-widths eps_1/2(I) vs exact 2e-SFA & Wang et al. (2026) s-pol FWHMs.
    """
    dd = json.load(open(DEEP_DIAG_JSON))
    ov = json.load(open(OVERLAY_JSON))

    fig = plt.figure(figsize=(10.0, 9.00))
    ax_a = fig.add_axes([0.095, 0.568, 0.385, 0.275])
    ax_b = fig.add_axes([0.580, 0.568, 0.385, 0.275])
    ax_c = fig.add_axes([0.095, 0.098, 0.385, 0.275])
    ax_d = fig.add_axes([0.580, 0.098, 0.385, 0.275])

    ladder = dd["pillar_b_3d_sae_lmax_convergence_ladder"]["lmax_ladder_eps000_020"]
    lmax_arr = np.array([r["l_max"] for r in ladder], dtype=float)
    x_idx = np.arange(len(lmax_arr))
    b55 = np.array([r["band_55_75_hann"]["beta_int"] for r in ladder])
    b50 = np.array([r["band_50_75_hann"]["beta_int"] for r in ladder])
    bh19 = np.array([r["harmonics_hann"]["H19"]["beta02"] for r in ladder])
    bh21 = np.array([r["harmonics_hann"]["H21"]["beta02"] for r in ladder])

    hann_p = dd["pillar_a_and_c_existing_6d_audit_and_stokes"]["hann"]
    b6_55_112 = hann_p["band_summary_eps020"]["SER_55_75"]["112ch"]["beta_int_020"]
    b6_55_293 = hann_p["band_summary_eps020"]["SER_55_75"]["293ch"]["beta_int_020"]
    b6_h19_112 = hann_p["per_harmonic"]["H19"]["beta02_112_acc"]
    b6_h19_293 = hann_p["per_harmonic"]["H19"]["beta02_293_acc"]

    # ---- Panel (a): 3D SAE l_max ladder (beta) ----
    ax_a.plot(x_idx, b55, "s-", color="#0284c7", lw=2.0, ms=5.6, zorder=5, label=r"SAE 55–75 eV")
    ax_a.plot(x_idx, b50, "o-", color="#059669", lw=1.9, ms=5.4, zorder=4.8, label=r"SAE 50–75 eV")
    ax_a.plot(x_idx, bh19, "^--", color="#dc2626", lw=1.7, ms=5.6, zorder=4.5, label=r"SAE H19")
    ax_a.plot(x_idx, bh21, "D:", color="#7c3aed", lw=1.7, ms=5.0, mfc="white", mew=1.4, zorder=4.6, label=r"SAE H21")
    ax_a.plot([0, 1], [b6_55_112, b6_55_293], "*", color="#fde047", mec="#111827", mew=1.2, ms=11.0,
              ls="none", zorder=7, label=r"6D 55–75 eV")
    ax_a.plot([0, 1], [b6_h19_112, b6_h19_293], "X", color="#991b1b", mec="white", mew=0.6, ms=7.8,
              ls="none", zorder=7, label=r"6D H19")

    ax_a.axhline(b55[-1], color="#0284c7", ls=":", lw=1.1, alpha=0.7)
    ax_a.set_xticks(x_idx)
    ax_a.set_xticklabels([str(int(l)) for l in lmax_arr])
    ax_a.set_xlim(-0.4, len(lmax_arr) - 0.6)
    ax_a.set_ylim(5.0, 118.0)
    ax_a.set_xlabel(r"Partial-wave cutoff $l_{\max}$", labelpad=3.5)
    ax_a.set_ylabel(r"SER decay rate $\beta$ ($\varepsilon=0.20$)", labelpad=4.0)
    ax_a.tick_params(top=True, right=True, which="both")
    ax_a.grid(True, which="major", ls=":", lw=0.6, color="#cbd5e1", alpha=0.75)
    leg_a = ax_a.legend(
        loc="lower left", bbox_to_anchor=(0.0, 1.045, 1.0, 0.28), mode="expand",
        ncol=2, fontsize=10.0, handlelength=1.45, handletextpad=0.30,
        columnspacing=0.45, borderpad=0.28, labelspacing=0.18, **LEGEND_STYLE,
    )
    leg_a.get_frame().set_linewidth(0.85)

    # ---- Panel (b): 3D SAE l_max ladder (circularity S_3/S_0) ----
    s55 = np.array([r["stokes_55_75_hann"]["continuous"]["net_S3_over_S0"] for r in ladder])
    s50 = np.array([r["stokes_50_75_hann"]["continuous"]["net_S3_over_S0"] for r in ladder])
    sh19 = np.array([r["harmonics_hann"]["H19"]["S3_over_S0"] for r in ladder])
    sh21 = np.array([r["harmonics_hann"]["H21"]["S3_over_S0"] for r in ladder])

    s6_55_112 = hann_p["band_integrated_stokes"]["SER_55_75"]["112ch_full_eps020"]["continuous"]["net_S3_over_S0"]
    s6_55_293 = hann_p["band_integrated_stokes"]["SER_55_75"]["293ch_full_eps020"]["continuous"]["net_S3_over_S0"]
    s6_h19_112 = hann_p["per_harmonic"]["H19"]["S3_over_S0_112_eps020"]
    s6_h19_293 = hann_p["per_harmonic"]["H19"]["S3_over_S0_293_eps020"]

    ax_b.axhline(0.0, color="#64748b", lw=0.9)
    ax_b.plot(x_idx, s55, "s-", color="#0284c7", lw=2.0, ms=5.6, zorder=5, label=r"SAE 55–75 eV")
    ax_b.plot(x_idx, s50, "o-", color="#059669", lw=1.9, ms=5.4, zorder=4.8, label=r"SAE 50–75 eV")
    ax_b.plot(x_idx, sh19, "^--", color="#dc2626", lw=1.7, ms=5.6, zorder=4.5, label=r"SAE H19")
    ax_b.plot(x_idx, sh21, "D:", color="#7c3aed", lw=1.7, ms=5.0, mfc="white", mew=1.4, zorder=4.6, label=r"SAE H21")
    ax_b.plot([0, 1], [s6_55_112, s6_55_293], "*", color="#fde047", mec="#111827", mew=1.2, ms=11.0,
              ls="none", zorder=7, label=r"6D 55–75 eV")
    ax_b.plot([0, 1], [s6_h19_112, s6_h19_293], "X", color="#991b1b", mec="white", mew=0.6, ms=7.8,
              ls="none", zorder=7, label=r"6D H19")

    ax_b.set_xticks(x_idx)
    ax_b.set_xticklabels([str(int(l)) for l in lmax_arr])
    ax_b.set_xlim(-0.4, len(lmax_arr) - 0.6)
    ax_b.set_ylim(-0.52, 0.95)
    ax_b.set_xlabel(r"Partial-wave cutoff $l_{\max}$", labelpad=3.5)
    ax_b.set_ylabel(r"Circularity $S_3/S_0$ ($\varepsilon=0.20$)", labelpad=4.0)
    ax_b.tick_params(top=True, right=True, which="both")
    ax_b.grid(True, which="major", ls=":", lw=0.6, color="#cbd5e1", alpha=0.75)
    leg_b = ax_b.legend(
        loc="lower left", bbox_to_anchor=(0.0, 1.045, 1.0, 0.28), mode="expand",
        ncol=2, fontsize=10.0, handlelength=1.45, handletextpad=0.30,
        columnspacing=0.45, borderpad=0.28, labelspacing=0.18, **LEGEND_STYLE,
    )
    leg_b.get_frame().set_linewidth(0.85)

    # ---- Panel (c): Band-Integrated Stokes Net Circularity ----
    bis = hann_p["band_integrated_stokes"]
    bands = ["SER_50_75", "DER_100_155", "DER_125_155", "DER_130_148"]
    b_labels = ["SER\n50–75", "DER\n100–155", "DER\n125–155", "DER\n130–148"]
    xb = np.arange(len(bands))
    wbar = 0.21

    vals_k0 = [bis[b]["112ch_kmax0_eps020"]["continuous"]["net_S3_over_S0"] for b in bands]
    vals_112 = [bis[b]["112ch_full_eps020"]["continuous"]["net_S3_over_S0"] for b in bands]
    vals_293 = [bis[b]["293ch_full_eps020"]["continuous"]["net_S3_over_S0"] for b in bands]
    sae31_50 = ladder[-1]["stokes_50_75_hann"]["continuous"]["net_S3_over_S0"]

    ax_c.bar(xb - wbar, vals_k0, width=wbar, color="#f59e0b", edgecolor="#92400e", lw=0.8, zorder=4, label=r"112-ch $K_{\max}=0$")
    ax_c.bar(xb, vals_112, width=wbar, color="#0284c7", edgecolor="#0c4a6e", lw=0.8, zorder=4, label=r"112-ch Full")
    ax_c.bar(xb + wbar, vals_293, width=wbar, color="#7c3aed", edgecolor="#4c1d95", lw=0.8, zorder=4, label=r"293-ch Full")
    ax_c.plot([0.0], [sae31_50], "D", color="#0f766e", mec="white", mew=1.0, ms=7.2, zorder=7, label=r"3D SAE ($l_{\max}=31$)")
    ax_c.axhline(2.0 * 0.20 / (1.0 + 0.20 ** 2), color="#475569", ls=":", lw=1.35, zorder=2, label=r"Driver (+0.385)")

    ax_c.set_xticks(xb)
    ax_c.set_xticklabels(b_labels)
    ax_c.set_ylim(0.0, 0.96)
    ax_c.set_xlabel(r"Spectral integration band (eV)", labelpad=3.5)
    ax_c.set_ylabel(r"Net band $S_3^{\mathrm{band}}/S_0^{\mathrm{band}}$", labelpad=4.0)
    ax_c.tick_params(top=True, right=True, which="both")
    ax_c.grid(True, axis="y", which="major", ls=":", lw=0.6, color="#cbd5e1", alpha=0.75)
    leg_c = ax_c.legend(
        loc="lower left", bbox_to_anchor=(0.0, 1.045, 1.0, 0.28), mode="expand",
        ncol=2, fontsize=10.0, handlelength=1.40, handletextpad=0.30,
        columnspacing=0.45, borderpad=0.28, labelspacing=0.18, **LEGEND_STYLE,
    )
    leg_c.get_frame().set_linewidth(0.85)

    # ---- Panel (d): Intensity Scaling & 3D Confocal Focal-Volume Averaging ----
    fmat = ov["focal_volume_intensity_matrix"]
    I_vals = np.array([0.90, 1.50, 1.80, 2.25])
    I_keys = ["I_0.90", "I_1.50", "I_1.80", "I_2.25"]
    ser_single = [fmat[k]["single_intensity"]["ser_eps_half"] for k in I_keys]
    ser_conf = [fmat[k]["confocal_3d"]["ser_eps_half"] for k in I_keys]
    d13_single = [fmat[k]["single_intensity"]["der_1p3_eps_half"] for k in I_keys]
    d13_conf = [fmat[k]["confocal_3d"]["der_1p3_eps_half"] for k in I_keys]

    sfa_sc = dd["pillar_d_quantum_elliptical_sfa_and_sc_sensitivity"]["quantum_sfa_intensity_scaling_090_to_225"]
    sfa_I = np.array([sfa_sc[k]["I_1e15_Wcm2"] for k in sorted(sfa_sc.keys())])
    sfa_ser = [sfa_sc[k]["SER_eps_half"] for k in sorted(sfa_sc.keys())]
    sfa_13 = [sfa_sc[k]["DER_1+3"]["eps_half"] for k in sorted(sfa_sc.keys())]

    ax_d.plot(I_vals, ser_single, "o--", color="#0284c7", mfc="white", mew=1.4, lw=1.6, ms=5.4, label=r"SC SER (single $I$)")
    ax_d.plot(I_vals, ser_conf, "o-", color="#0284c7", lw=2.0, ms=5.6, label=r"SC SER (3D focal)")
    ax_d.plot(I_vals, d13_single, "s--", color="#7c3aed", mfc="white", mew=1.4, lw=1.6, ms=5.2, label=r"SC $1+3$ (single $I$)")
    ax_d.plot(I_vals, d13_conf, "s-", color="#7c3aed", lw=2.0, ms=5.4, label=r"SC $1+3$ (3D focal)")
    ax_d.plot(sfa_I, sfa_ser, ":", color="#0c4a6e", lw=1.8, label=r"2e-SFA SER / $1+3$")
    ax_d.plot(sfa_I, sfa_13, ":", color="#4c1d95", lw=1.8)
    w_s = ov["wang2026_fwhm_analysis"]["s_pol"]
    ax_d.plot([2.25, 2.25], [w_s["ideal_qwp_eps_half_ser"], w_s["ideal_qwp_eps_half_der"]],
              "*", color="#fde047", mec="#be185d", mew=1.25, ms=11.0, ls="none", zorder=7,
              label=r"Wang 2026 ($s$-pol)")

    ax_d.set_xlim(0.80, 2.38)
    ax_d.set_ylim(0.06, 0.175)
    ax_d.set_xlabel(r"Peak laser intensity $I_0$ ($10^{15}\,\mathrm{W/cm^2}$)", labelpad=3.5)
    ax_d.set_ylabel(r"Ellipticity half-width $\varepsilon_{1/2}$", labelpad=4.0)
    ax_d.tick_params(top=True, right=True, which="both")
    ax_d.grid(True, which="major", ls=":", lw=0.6, color="#cbd5e1", alpha=0.75)
    leg_d = ax_d.legend(
        loc="lower left", bbox_to_anchor=(0.0, 1.045, 1.0, 0.28), mode="expand",
        ncol=2, fontsize=10.0, handlelength=1.40, handletextpad=0.28,
        columnspacing=0.40, borderpad=0.28, labelspacing=0.18, **LEGEND_STYLE,
    )
    leg_d.get_frame().set_linewidth(0.85)

    fig.text(0.018, 0.968, "(a)", fontsize=15.0, fontweight="bold", va="top", ha="left")
    fig.text(0.503, 0.968, "(b)", fontsize=15.0, fontweight="bold", va="top", ha="left")
    fig.text(0.018, 0.490, "(c)", fontsize=15.0, fontweight="bold", va="top", ha="left")
    fig.text(0.503, 0.490, "(d)", fontsize=15.0, fontweight="bold", va="top", ha="left")

    pdf_path = os.path.join(OUT_DIR, "figS4_convergence_stokes_overlay.pdf")
    png_path = os.path.join(OUT_DIR, "figS4_convergence_stokes_overlay.png")
    fig.savefig(pdf_path)
    fig.savefig(png_path, dpi=220)
    plt.close(fig)
    return pdf_path


def main():
    parser = argparse.ArgumentParser(description="Generate Supplemental Material figures S1-S4.")
    parser.add_argument("--data-root", default=DEFAULT_DATA_ROOT)
    args = parser.parse_args()

    t0 = time.perf_counter()
    os.makedirs(OUT_DIR, exist_ok=True)
    configure_style()
    p1 = make_figS1_gauge_and_nyquist(args.data_root)
    p2 = make_figS2_mainelliptical_diagnostics(args.data_root)
    p3 = make_figS3_semiclassical_yields()
    p4 = make_figS4_convergence_stokes_overlay()
    print(f"Generated 4 Supplemental Material figures in {time.perf_counter() - t0:.2f} s:")
    for p in (p1, p2, p3, p4):
        print(" ", p)


if __name__ == "__main__":
    main()
