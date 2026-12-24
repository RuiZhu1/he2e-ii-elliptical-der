#!/usr/bin/env python3
"""
Generate PRL Main Text Figures 2, 3, and 4 for the standalone Elliptical 6D
Two-Electron HHG manuscript (zero entanglement figures or metrics):
  - Fig. 2 (1-col, 4.82 x 4.02 in): Full-6D elliptical HHG spectra S_0(hbar Omega)
            vs identical-grid V_ee=0 controls.
  - Fig. 3 (2-col, 10.00 x 4.75 in):
            (a) Normalized harmonic yields Y(eps)/Y(0) + [Y_SER]^2 + 2D semiclassical
                + matched 8-cycle converged 3D SAE + same-basis K_max=0 + 293-ch check.
            (b) Full-height harmonic-resolved decay rate alpha(E) with synchronized
                secondary right axis eps_1/2 = sqrt(ln 2 / alpha), unified odd/even < 0.4
                dip classification ({H31, H37, H41}), and matched 293-ch SER/DER bands.
  - Fig. 4 (2-col, 10.00 x 4.55 in):
            (a) 2D semiclassical required launch speeds |v_{perp,j}^{(0)}(eps)| for
                1e SER, Case II (1+2), Case III (1+3), and Case I (V_ee=0 vs V_ee=1).
            (b) Harmonic-resolved circularity |S_3|/S_0 (with SNR < 10 masked at eps=0.45),
                converged 3D SAE SER circularity benchmark (l_max=31), same-basis 112-ch
                K_max=0 vs Full 6D helicity contrast (eps=0.20), and basis-stable
                100-155 eV DER band-integrated circularity (+0.43 in both 112- and 293-ch).

Strictly obeys APS/PRL print-legible figure rules: zero subplot titles, zero interior
legends/callouts, standardized external light legends (>= 10.0 pt), 0.00 pt aligned panel letters.
"""
import argparse
import csv
import glob
import json
import math
import os
import re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_DATA_ROOT = "/home/marcelo-group/Desktop/he2e-iii-entanglement/results/lineshine_real"
DEFAULT_SAE_DIR = os.path.join(ROOT, "results", "zerg_audit", "sae_ladder")
DEEP_DIAG_JSON = os.path.join(ROOT, "results", "zerg_audit", "p2_deep_diagnostics.json")

HA_EV = 27.211386245988
OMEGA_400 = 0.1139083788875
H1_EV = OMEGA_400 * HA_EV
E0_AU = 0.160141
UP_EV = (E0_AU ** 2) / (4.0 * OMEGA_400 ** 2) * HA_EV
IP1_EV = 0.90357 * HA_EV
IP2_EV = 2.0 * HA_EV
CUTOFF_SER_EV = IP1_EV + 3.17 * UP_EV
CUTOFF_HEP_EV = IP2_EV + 3.17 * UP_EV

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["STIXGeneral", "DejaVu Serif", "Times New Roman"],
    "mathtext.fontset": "stix",
    "font.size": 12.0,
    "axes.labelsize": 13.0,
    "axes.titlesize": 13.0,
    "xtick.labelsize": 11.2,
    "ytick.labelsize": 11.2,
    "legend.fontsize": 10.0,
    "axes.linewidth": 1.0,
    "xtick.major.width": 0.9,
    "ytick.major.width": 0.9,
    "xtick.minor.width": 0.65,
    "ytick.minor.width": 0.65,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.major.size": 4.8,
    "ytick.major.size": 4.8,
    "xtick.minor.size": 2.6,
    "ytick.minor.size": 2.6,
    "lines.linewidth": 1.7,
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

LEGEND_STYLE = dict(
    frameon=True,
    facecolor="#f8fafc",
    edgecolor="#cbd5e1",
    framealpha=0.96,
    fancybox=True,
)


def load_csv(path):
    with open(path, "r") as f:
        r = csv.DictReader(f)
        cols = {k: [] for k in r.fieldnames}
        for row in r:
            for k, v in row.items():
                cols[k].append(float(v))
    return {k: np.array(v, dtype=float) for k, v in cols.items()}


def parse_eps(path):
    m = re.search(r"eps(\d+)", os.path.basename(path))
    if not m:
        return None
    s = m.group(1)
    return float(s[0] + "." + s[1:])


def compute_hhg_xy(data):
    t = data["t"]
    dt = float(t[1] - t[0])
    w = np.hanning(len(t))
    nfft = 1 << (len(t) - 1).bit_length()
    ax = (data["acc_x"] - np.mean(data["acc_x"])) * w
    ay = (data["acc_y"] - np.mean(data["acc_y"])) * w
    Ax = np.fft.rfft(ax, n=nfft) * dt
    Ay = np.fft.rfft(ay, n=nfft) * dt
    freqs_au = 2.0 * math.pi * np.fft.rfftfreq(nfft, d=dt)
    ev = freqs_au * HA_EV
    S0 = np.abs(Ax) ** 2 + np.abs(Ay) ** 2
    S1 = np.abs(Ax) ** 2 - np.abs(Ay) ** 2
    S2 = 2.0 * np.real(Ax * np.conj(Ay))
    S3 = 2.0 * np.imag(Ax * np.conj(Ay))
    return ev, S0, S1, S2, S3


def harmonic_metrics(ev, S0, S1, S2, S3, hn, half_w=0.45):
    h = ev / H1_EV
    m = np.abs(h - hn) <= half_w
    s0 = float(np.trapezoid(S0[m], h[m]))
    if s0 <= 0.0:
        return {"yield": 0.0, "s3_norm": 0.0, "abs_s3_norm": 0.0}
    s3 = float(np.trapezoid(S3[m], h[m]))
    s3n = max(-1.0, min(1.0, s3 / s0))
    return {"yield": s0, "s3_norm": s3n, "abs_s3_norm": abs(s3n)}


def band_yield(ev, S0, emin, emax):
    m = (ev >= emin) & (ev <= emax)
    return float(np.trapezoid(S0[m], ev[m]))


def band_median(ev, S0, emin, emax):
    m = (ev >= emin) & (ev <= emax)
    return float(np.median(S0[m]))


def fit_gaussian_alpha(eps_arr, y_norm, max_eps=0.305):
    e = np.array(eps_arr, dtype=float)
    y = np.maximum(np.array(y_norm, dtype=float), 1e-300)
    m = (e > 0.0) & (e <= max_eps)
    e2 = e[m] ** 2
    ly = np.log(y[m])
    alpha = float(-np.sum(e2 * ly) / max(np.sum(e2 ** 2), 1e-30))
    eps_half = math.sqrt(math.log(2.0) / max(alpha, 1e-12))
    return alpha, eps_half


def load_dataset(csv_files, odd_harms):
    ds = {}
    for p in sorted(csv_files):
        eps = parse_eps(p)
        if eps is None:
            continue
        d = load_csv(p)
        jp = p.replace(".csv", ".json")
        meta = json.load(open(jp)) if os.path.exists(jp) else {}
        ev, S0, S1, S2, S3 = compute_hhg_xy(d)
        harms = {hn: harmonic_metrics(ev, S0, S1, S2, S3, hn) for hn in odd_harms}
        ds[eps] = {
            "eps": eps, "ev": ev, "S0": S0, "S3": S3, "harms": harms, "meta": meta,
            "ser_band_50_75": band_yield(ev, S0, 50.0, 75.0),
            "ser_band": band_yield(ev, S0, 55.0, 75.0),
            "der_band_95_155": band_yield(ev, S0, 95.0, 155.0),
            "der_band_100_155": band_yield(ev, S0, 100.0, 155.0),
            "der_band_125_155": band_yield(ev, S0, 125.0, 155.0),
            "der_med_100_140": band_median(ev, S0, 100.0, 140.0),
            "der_med_125_155": band_median(ev, S0, 125.0, 155.0),
        }
    return ds


def make_fig2_spectra(full_ds, vee0_ds, out_dir):
    """Fig. 2 (1-column, 4.82 x 4.02 in): Full-6D elliptical HHG spectra vs V_ee=0."""
    w_in, h_in = 4.82, 4.02
    fig = plt.figure(figsize=(w_in, h_in))
    ax = fig.add_axes([0.195, 0.135, 0.775, 0.525])

    ev0 = full_ds[0.0]["ev"]
    s0_0 = full_ds[0.0]["S0"]
    ref_peak = float(np.max(s0_0[(ev0 >= 15.0) & (ev0 <= 80.0)]))

    # Harmonized primary SER (50-75 eV) and correlated DER (100-155 eV) windows
    ax.axvspan(50.0, 75.0, color="#e0f2fe", alpha=0.80, zorder=0, lw=0)
    ax.axvspan(100.0, 155.0, color="#f3e8ff", alpha=0.72, zorder=0, lw=0)
    ax.axvline(CUTOFF_SER_EV, color="#0369a1", ls="--", lw=1.25, zorder=2, alpha=0.90)
    ax.axvline(CUTOFF_HEP_EV, color="#475569", ls="-.", lw=1.25, zorder=2, alpha=0.90)

    palette = {0.00: "#1e1b4b", 0.10: "#0284c7", 0.20: "#0d9488", 0.30: "#d97706", 0.50: "#dc2626"}
    plot_eps = [e for e in sorted(full_ds.keys()) if round(e * 100) in {0, 10, 20, 30, 50}]

    for i, e in enumerate(plot_eps):
        ev, s0 = full_ds[e]["ev"], full_ds[e]["S0"]
        m = (ev >= 15.0) & (ev <= 185.0)
        lw = 1.65 if e == 0.0 else 1.35
        ax.semilogy(ev[m], np.maximum(s0[m] / ref_peak, 1e-21),
                    lw=lw, color=palette[round(e, 2)], alpha=0.96, zorder=4 + i * 0.1,
                    label=rf"$\varepsilon={e:.2f}$")

    if 0.0 in vee0_ds:
        ev, sv = vee0_ds[0.0]["ev"], vee0_ds[0.0]["S0"]
        m = (ev >= 15.0) & (ev <= 185.0)
        ax.semilogy(ev[m], np.maximum(sv[m] / ref_peak, 1e-21),
                    ls="--", lw=1.35, color="#475569", alpha=0.92, zorder=3,
                    label=r"$V_{ee}=0\ (\varepsilon=0)$")
    if 0.20 in vee0_ds:
        ev, sv = vee0_ds[0.20]["ev"], vee0_ds[0.20]["S0"]
        m = (ev >= 15.0) & (ev <= 185.0)
        ax.semilogy(ev[m], np.maximum(sv[m] / ref_peak, 1e-21),
                    ls=":", lw=1.45, color="#0f172a", alpha=0.88, zorder=3,
                    label=r"$V_{ee}=0\ (\varepsilon=0.20)$")

    ax.set_xlim(15.0, 185.0)
    ax.set_ylim(1e-19, 12.0)
    ax.set_xlabel(r"Photon energy $\hbar\Omega$ (eV)", labelpad=4.0)
    ax.set_ylabel(r"Normalized HHG power $S_0$", labelpad=4.0)
    ax.xaxis.set_major_locator(mticker.MultipleLocator(25))
    ax.xaxis.set_minor_locator(mticker.MultipleLocator(5))
    ax.set_yticks([1e-18, 1e-15, 1e-12, 1e-9, 1e-6, 1e-3, 1e0])
    ax.tick_params(axis="y", right=True, which="both")
    ax.grid(True, which="major", ls=":", lw=0.6, color="#cbd5e1", alpha=0.75)

    ax_top = ax.twiny()
    ax_top.set_xlim(15.0 / H1_EV, 185.0 / H1_EV)
    ax_top.set_xticks([11, 21, 31, 41, 51])
    ax_top.set_xticklabels(["11", "21", "31", "41", "51"])
    ax_top.xaxis.set_minor_locator(mticker.MultipleLocator(2))
    ax_top.set_xlabel(r"Harmonic order $q$", labelpad=4.0, fontsize=12.5)
    ax_top.tick_params(axis="x", direction="in", labelsize=11.0)

    handles, labels = ax.get_legend_handles_labels()
    leg = fig.legend(
        handles, labels, loc="lower left",
        bbox_to_anchor=(0.195, 0.785, 0.775, 0.195), mode="expand",
        ncol=2, fontsize=10.0, handlelength=1.65, handletextpad=0.35,
        columnspacing=0.60, borderpad=0.32, labelspacing=0.20, **LEGEND_STYLE,
    )
    leg.get_frame().set_linewidth(0.85)

    pdf_path = os.path.join(out_dir, "fig2_spectra.pdf")
    png_path = os.path.join(out_dir, "fig2_spectra.png")
    fig.savefig(pdf_path)
    fig.savefig(png_path, dpi=220)
    plt.close(fig)
    return w_in, h_in, pdf_path


def make_fig3_cooperative_law(full_ds, sae_ds, kmax0_ds, conv293_ds, semiclass_res,
                              harm_fits, kmax0_fits, alpha_ser, alpha_der, out_dir):
    """
    Fig. 3 (2-column, 10.00 x 4.75 in -> 7.00 x 3.33 in at 0.70x):
      (a) Cooperative ellipticity law Y(eps)/Y(0) across matched 8-cycle 3D SAE (l_max=12),
          6D SER, 6D DER, same-basis K_max=0, expanded 293-ch check, [Y_SER]^2, and 2D SC 2e.
      (b) FULL-HEIGHT harmonic-resolved decay rate alpha(E) with synchronized secondary
          right axis eps_1/2 = sqrt(ln 2 / alpha), unified odd/even < 0.4 dips ({H31, H37, H41}),
          and matched 293-ch SER (50-75 eV) & DER (125-155 eV) bars.
    Exact 0.00 pt aligned panels & identical 5-row external legend boxes (>= 10.0 pt).
    """
    w_in, h_in = 10.00, 4.75
    fig = plt.figure(figsize=(w_in, h_in))

    ax_a = fig.add_axes([0.088, 0.130, 0.372, 0.555])
    ax_b = fig.add_axes([0.548, 0.130, 0.368, 0.555])

    e_max = 0.50
    e_dense = np.linspace(0.0, e_max + 0.015, 260)

    def rel_harm(ds, hn):
        ek = sorted(ds.keys())
        y0 = ds[ek[0]]["harms"][hn]["yield"]
        return np.array(ek), np.array([ds[e]["harms"][hn]["yield"] / max(y0, 1e-300) for e in ek])

    # ---- Panel (a) ----
    ax_a.semilogy(e_dense, np.exp(-alpha_ser * e_dense ** 2), ls=":", lw=2.2, color="#0284c7",
                  zorder=2, label=r"1e fit $e^{-\alpha_{1\mathrm{e}}\varepsilon^2}$")
    ax_a.semilogy(e_dense, np.exp(-2.0 * alpha_ser * e_dense ** 2), ls="--", lw=2.3, color="#111827",
                  zorder=2.5, label=r"2e law $[Y_{\mathrm{SER}}]^2$")

    sc_eps = np.array([r["eps"] for r in semiclass_res["der"]])
    sc_c2 = np.array([r["c2_vee"]["rel_yield"] for r in semiclass_res["der"]])
    ax_a.semilogy(sc_eps, sc_c2, ls="-.", lw=2.0, color="#059669", zorder=3.0,
                  label=r"2D SC 2e ($1+2$)")

    if sae_ds:
        se, sy = rel_harm(sae_ds, 21)
        ax_a.semilogy(se, sy, "^--", color="#64748b", lw=1.4, ms=5.6,
                      mfc="white", mew=1.3, zorder=4, label=r"3D SAE (H21)")

    e6, y21 = rel_harm(full_ds, 21)
    _, y35 = rel_harm(full_ds, 35)
    _, y43 = rel_harm(full_ds, 43)
    _, y45 = rel_harm(full_ds, 45)
    ax_a.semilogy(e6, y21, "o-", color="#0284c7", lw=2.0, ms=5.8, zorder=6, label=r"6D SER (H21)")
    ax_a.semilogy(e6, y35, "v-", color="#0d9488", lw=1.85, ms=5.8, zorder=5.5, label=r"6D DER (H35)")
    ax_a.semilogy(e6, y43, "s-", color="#7c3aed", lw=1.95, ms=5.4, zorder=6, label=r"6D DER (H43)")
    ax_a.semilogy(e6, y45, "D-", color="#be185d", lw=1.85, ms=5.0, zorder=5.8, label=r"6D DER (H45)")

    kf_map = {h["harmonic"]: h for h in kmax0_fits}
    ek0, yk35 = rel_harm(kmax0_ds, 35)
    _, yk45 = rel_harm(kmax0_ds, 45)
    ek_dense = np.linspace(0.0, float(np.max(ek0)), 120)
    ax_a.semilogy(ek_dense, np.exp(-kf_map[35]["alpha"] * ek_dense ** 2), ":", color="#d97706", lw=1.45, zorder=6.3)
    ax_a.semilogy(ek0, yk35, "v", color="#d97706", ls="none", ms=6.2, mfc="white", mew=1.5, zorder=6.5)
    ax_a.semilogy(ek_dense, np.exp(-kf_map[45]["alpha"] * ek_dense ** 2), ":", color="#d97706", lw=1.45, zorder=6.4)
    ax_a.semilogy(ek0, yk45, "D", color="#d97706", ls="none", ms=5.8, mfc="white", mew=1.5, zorder=6.6)
    ax_a.semilogy([], [], "D:", color="#d97706", lw=1.45, ms=5.5, mfc="white", mew=1.4, label=r"$K_{\max}=0$ (H35, 45)")

    r293_95 = conv293_ds[0.20]["der_band_95_155"] / conv293_ds[0.0]["der_band_95_155"]
    r293_125 = conv293_ds[0.20]["der_band_125_155"] / conv293_ds[0.0]["der_band_125_155"]
    r293_ser50 = conv293_ds[0.20]["ser_band_50_75"] / conv293_ds[0.0]["ser_band_50_75"]
    ax_a.plot([0.20, 0.20], [r293_95, r293_125], "-", color="#991b1b", lw=1.5, zorder=7.2)
    ax_a.semilogy([0.20], [r293_125], "*", color="#fde047", mec="#991b1b", mew=1.25, ms=10.5,
                  ls="none", zorder=7.5, label=r"293-ch ($\varepsilon=0.20$)")
    ax_a.semilogy([0.20], [r293_95], "*", color="#fde047", mec="#991b1b", mew=1.25, ms=10.0, ls="none", zorder=7.5)

    ax_a.set_xlim(-0.015, e_max + 0.018)
    ax_a.set_ylim(3.5e-6, 2.5)
    ax_a.set_xlabel(r"Driving ellipticity $\varepsilon$", labelpad=4.0)
    ax_a.set_ylabel(r"Normalized harmonic yield $Y(\varepsilon)/Y(0)$", labelpad=4.0)
    ax_a.xaxis.set_major_locator(mticker.MultipleLocator(0.1))
    ax_a.xaxis.set_minor_locator(mticker.MultipleLocator(0.05))
    ax_a.yaxis.set_major_locator(mticker.LogLocator(base=10.0, numticks=8))
    ax_a.tick_params(top=True, right=True, which="both")
    ax_a.grid(True, which="major", ls=":", lw=0.6, color="#cbd5e1", alpha=0.75)

    ha, la = ax_a.get_legend_handles_labels()
    leg_a = ax_a.legend(
        ha, la, loc="lower left", bbox_to_anchor=(0.0, 1.035, 1.0, 0.34),
        mode="expand", ncol=2, fontsize=10.0, handlelength=1.65, handletextpad=0.30,
        columnspacing=0.50, borderpad=0.32, labelspacing=0.20, **LEGEND_STYLE,
    )
    leg_a.get_frame().set_linewidth(0.85)

    # ---- Panel (b): Full-Height Decay Rate alpha(E) + Right Axis eps_1/2 ----
    ax_b.axvspan(50.0, 75.0, color="#e0f2fe", alpha=0.80, zorder=0, lw=0)
    ax_b.axvspan(100.0, 155.0, color="#f3e8ff", alpha=0.72, zorder=0, lw=0)

    ev_all = np.array([h["energy_ev"] for h in harm_fits])
    al_all = np.array([h["alpha"] for h in harm_fits])
    hn_all = np.array([h["harmonic"] for h in harm_fits])
    # Unified objective dip set across Main Text & SM: odd/even contrast < 0.4 -> {H31, H37, H41}
    dip_set = {31, 37, 41}
    is_dip = np.array([hn in dip_set for hn in hn_all])
    is_clean = ~is_dip

    ax_b.axhline(alpha_ser, color="#0284c7", ls="--", lw=1.55, zorder=2,
                 label=rf"$\alpha_{{\mathrm{{SER}}}}={alpha_ser:.1f}$")
    ax_b.axhline(2.0 * alpha_ser, color="#111827", ls=":", lw=1.75, zorder=2,
                 label=rf"$2\alpha_{{\mathrm{{SER}}}}={2.0*alpha_ser:.1f}$")
    ax_b.axhline(alpha_der, color="#7c3aed", ls="-.", lw=1.55, alpha=0.90, zorder=2,
                 label=rf"$\alpha_{{\mathrm{{DER}}}}={alpha_der:.1f}$")

    al_sc_c2 = 73.0
    ax_b.axhline(al_sc_c2, color="#059669", ls=(0, (5, 2, 1, 2)), lw=1.45, alpha=0.88, zorder=2.2,
                 label=rf"2D SC $1+2$ ({al_sc_c2:.1f})")

    # Connect contiguous non-dip harmonic segments cleanly
    for seg_mask in [
        (hn_all <= 29) & is_clean,
        (hn_all >= 33) & (hn_all <= 35) & is_clean,
        (hn_all >= 43) & is_clean,
    ]:
        ax_b.plot(ev_all[seg_mask], al_all[seg_mask], "-", lw=2.1, color="#7c3aed", zorder=4)

    ax_b.plot(ev_all[is_clean], al_all[is_clean], "o", color="#7c3aed", ms=6.4, zorder=5,
              label=r"6D clean $\alpha$")
    ax_b.plot(ev_all[is_dip], al_all[is_dip], "o", color="#7c3aed", mfc="white",
              mew=1.6, ms=6.4, zorder=5, label=r"$\varepsilon=0$ dips")

    if sae_ds:
        _, sy21 = rel_harm(sae_ds, 21)
        al_sae, _ = fit_gaussian_alpha(sorted(sae_ds.keys()), sy21)
        ax_b.plot([21 * H1_EV], [al_sae], "^", color="#64748b", mfc="white", mew=1.5, ms=6.6,
                  zorder=5.2, label=r"3D SAE (H21)")

    k_harms = {21, 33, 35, 43, 45, 47}
    ev_k = np.array([h["energy_ev"] for h in kmax0_fits if h["harmonic"] in k_harms])
    al_k = np.array([h["alpha"] for h in kmax0_fits if h["harmonic"] in k_harms])
    hn_k = np.array([h["harmonic"] for h in kmax0_fits if h["harmonic"] in k_harms])
    m_kder = hn_k >= 33
    ax_b.plot(ev_k[m_kder], al_k[m_kder], "--", lw=1.55, color="#d97706", alpha=0.92, zorder=4.6)
    ax_b.plot(ev_k, al_k, "D", color="#d97706", mfc="#fef3c7", mew=1.5, ms=5.8, zorder=5.4,
              label=r"112-ch $K_{\max}=0$")

    # Expanded 293-ch matched SER (50-75 eV) and DER (125-155 eV) bands at eps=0.20
    al293_ser50 = -math.log(max(r293_ser50, 1e-300)) / (0.20 ** 2)
    al293_125 = -math.log(max(r293_125, 1e-300)) / (0.20 ** 2)
    ax_b.plot([50.0, 75.0], [al293_ser50, al293_ser50], "-", color="#991b1b", lw=1.9, zorder=5.6)
    ax_b.plot([62.5], [al293_ser50], "*", color="#fde047", mec="#991b1b", mew=1.25, ms=10.2, zorder=5.8)
    ax_b.plot([125.0, 154.0], [al293_125, al293_125], "-", color="#991b1b", lw=1.9, zorder=5.6)
    ax_b.plot([139.5], [al293_125], "*", color="#fde047", mec="#991b1b", mew=1.25, ms=10.2,
              zorder=5.8, label=r"293-ch bands")

    ax_b.set_xlim(49.0, 155.0)
    ax_b.set_ylim(9.0, 88.0)
    ax_b.set_xlabel(r"Photon energy $\hbar\Omega$ (eV)", labelpad=4.0)
    ax_b.set_ylabel(r"Decay rate $\alpha$", color="#5b21b6", labelpad=4.0)
    ax_b.tick_params(axis="y", colors="#5b21b6")
    ax_b.tick_params(axis="x", top=True)
    ax_b.xaxis.set_major_locator(mticker.MultipleLocator(20))
    ax_b.xaxis.set_minor_locator(mticker.MultipleLocator(5))
    ax_b.yaxis.set_major_locator(mticker.MultipleLocator(15))
    ax_b.grid(True, which="major", ls=":", lw=0.6, color="#cbd5e1", alpha=0.75)

    def alpha_to_eh(a):
        return np.sqrt(np.log(2.0) / np.maximum(np.asarray(a, dtype=float), 1e-6))

    def eh_to_alpha(eh):
        return np.log(2.0) / (np.maximum(np.asarray(eh, dtype=float), 1e-6) ** 2)

    sec_y = ax_b.secondary_yaxis("right", functions=(alpha_to_eh, eh_to_alpha))
    sec_y.set_yticks([0.22, 0.16, 0.13, 0.11, 0.10, 0.09])
    sec_y.set_yticklabels(["0.22", "0.16", "0.13", "0.11", "0.10", "0.09"])
    sec_y.set_ylabel(r"Half-width $\varepsilon_{1/2}$", color="#0f766e", labelpad=5.0)
    sec_y.tick_params(axis="y", colors="#0f766e", labelsize=10.8, direction="in", length=4.5, width=0.9)

    hb, lb = ax_b.get_legend_handles_labels()
    leg_b = ax_b.legend(
        hb, lb, loc="lower left", bbox_to_anchor=(0.0, 1.035, 1.0, 0.34),
        mode="expand", ncol=2, fontsize=10.0, handlelength=1.55, handletextpad=0.30,
        columnspacing=0.45, borderpad=0.32, labelspacing=0.20, **LEGEND_STYLE,
    )
    leg_b.get_frame().set_linewidth(0.85)

    fig.text(0.014, 0.982, "(a)", fontsize=15.0, fontweight="bold", va="top", ha="left")
    fig.text(0.492, 0.982, "(b)", fontsize=15.0, fontweight="bold", va="top", ha="left")

    pdf_path = os.path.join(out_dir, "fig3_cooperative_law.pdf")
    png_path = os.path.join(out_dir, "fig3_cooperative_law.png")
    fig.savefig(pdf_path)
    fig.savefig(png_path, dpi=220)
    plt.close(fig)
    return w_in, h_in, pdf_path


def make_fig4_scattering_circularity(full_ds, kmax0_ds, semiclass_res, deep_diag, harm_fits, out_dir):
    """
    Fig. 4 (2-column, 10.00 x 4.55 in):
      (a) First-principles 2D semiclassical required launch speeds |v_{perp,j}^{(0)}(eps)|
          for 1e SER, Case II (1+2), Case III (1+3), and Case I (V_ee=0 vs V_ee=1).
      (b) Harmonic-resolved circularity |S_3|/S_0 across SER (50-75 eV) and DER (100-155 eV):
          6D Full at eps=0.20, 0.30, 0.45 (with SNR < 10 masked: H45, H47, H49 withheld at 0.45),
          converged 3D SAE SER circularity (l_max=31, eps=0.20), same-basis 112-ch K_max=0,
          and basis-stable 100-155 eV DER band-integrated net circularity (+0.43 in 112 & 293-ch).
    Exact 0.00 pt aligned panels & uniform 4-row x 2-col external legends (10.0 pt)!
    """
    w_in, h_in = 10.00, 4.55
    fig = plt.figure(figsize=(w_in, h_in))

    ax_a = fig.add_axes([0.088, 0.135, 0.382, 0.565])
    ax_b = fig.add_axes([0.578, 0.135, 0.382, 0.565])

    # ---- Panel (a): Semiclassical Transverse Launch Speeds (8 curves = 4 rows) ----
    eps_sc = np.array([r["eps"] for r in semiclass_res["ser"]])
    v_ser = np.array([abs(r["ser_vy0_cut"]) for r in semiclass_res["ser"]])
    v_c2_e1 = np.array([abs(r["c2_vee"]["vy1_req"]) for r in semiclass_res["der"]])
    v_c2_e2 = np.array([abs(r["c2_vee"]["vy2_req"]) for r in semiclass_res["der"]])
    v_c3_e1 = np.array([abs(r["c3_vee"]["vy1_req"]) for r in semiclass_res["der"]])
    v_c3_e2 = np.array([abs(r["c3_vee"]["vy2_req"]) for r in semiclass_res["der"]])
    v_c1_nov = np.array([abs(r["c1_nov"]["vy1_req"]) for r in semiclass_res["der"]])
    v_c1_v1 = np.array([abs(r["c1_vee"]["vy1_req"]) for r in semiclass_res["der"]])
    v_c1_v2 = np.array([abs(r["c1_vee"]["vy2_req"]) for r in semiclass_res["der"]])

    ax_a.plot(eps_sc, v_ser, "o-", color="#0284c7", lw=1.95, ms=5.0, label=r"1e SER cutoff")
    ax_a.plot(eps_sc, v_c2_e1, "s-", color="#059669", lw=1.85, ms=4.8, label=r"$1+2$, $e_1$")
    ax_a.plot(eps_sc, v_c2_e2, "v--", color="#0d9488", lw=1.65, ms=5.0, label=r"$1+2$, $e_2$")
    ax_a.plot(eps_sc, v_c3_e1, "p-", color="#1e1b4b", lw=1.65, ms=5.0, label=r"$1+3$, $e_1$")
    ax_a.plot(eps_sc, v_c3_e2, "p--", color="#475569", lw=1.50, ms=4.8, mfc="white", mew=1.2, label=r"$1+3$, $e_2$")
    ax_a.plot(eps_sc, v_c1_nov, "D:", color="#d97706", lw=1.70, ms=4.8, mfc="white", mew=1.4,
              label=r"$1+1$ ($V_{ee}=0$)")
    ax_a.plot(eps_sc, v_c1_v1, "^-", color="#be185d", lw=1.90, ms=5.0, label=r"$1+1$ ($V_{ee}=1$), $e_1$")
    ax_a.plot(eps_sc, v_c1_v2, "^--", color="#7c3aed", lw=1.65, ms=4.8, mfc="white", mew=1.3,
              label=r"$1+1$ ($V_{ee}=1$), $e_2$")

    ax_a.set_xlim(-0.015, 0.515)
    ax_a.set_ylim(-0.02, 0.96)
    ax_a.set_xlabel(r"Driving ellipticity $\varepsilon$", labelpad=4.0)
    ax_a.set_ylabel(r"Transverse launch speed $|v_{\perp,j}^{(0)}|$ (a.u.)", labelpad=4.0)
    ax_a.xaxis.set_major_locator(mticker.MultipleLocator(0.1))
    ax_a.xaxis.set_minor_locator(mticker.MultipleLocator(0.05))
    ax_a.tick_params(top=True, right=True, which="both")
    ax_a.grid(True, which="major", ls=":", lw=0.6, color="#cbd5e1", alpha=0.75)

    leg_a = ax_a.legend(
        loc="lower left", bbox_to_anchor=(0.0, 1.035, 1.0, 0.30), mode="expand",
        ncol=2, fontsize=10.0, handlelength=1.60, handletextpad=0.30,
        columnspacing=0.45, borderpad=0.30, labelspacing=0.20, **LEGEND_STYLE,
    )
    leg_a.get_frame().set_linewidth(0.85)

    # ---- Panel (b): Circularity |S_3|/S_0, SNR Masking, 3D SAE Benchmark & Band Invariant ----
    ax_b.axvspan(50.0, 75.0, color="#e0f2fe", alpha=0.80, zorder=0, lw=0)
    ax_b.axvspan(100.0, 155.0, color="#f3e8ff", alpha=0.72, zorder=0, lw=0)

    ev_all = np.array([h["energy_ev"] for h in harm_fits])
    hn_all = np.array([int(h["harmonic"]) for h in harm_fits])

    s3_030 = np.array([full_ds[0.30]["harms"][q]["abs_s3_norm"] for q in hn_all])
    s3_045 = np.array([full_ds[0.45]["harms"][q]["abs_s3_norm"] for q in hn_all])
    s3_020_full = np.array([full_ds[0.20]["harms"][q]["abs_s3_norm"] for q in hn_all])
    s3_020_k0 = np.array([kmax0_ds[0.20]["harms"][q]["abs_s3_norm"] for q in hn_all])

    # Strictly withhold points failing SNR >= 10 under either Hann or sin^4 window at eps=0.45
    snr_h45 = deep_diag["pillar_a_and_c_existing_6d_audit_and_stokes"]["hann"]["snr_tables"]["112ch_full"]["0.45"]
    snr_s45 = deep_diag["pillar_a_and_c_existing_6d_audit_and_stokes"]["sin4"]["snr_tables"]["112ch_full"]["0.45"]
    valid_045 = np.array([
        min(snr_h45.get(f"H{q}", 1e9), snr_s45.get(f"H{q}", 1e9)) >= 10.0 for q in hn_all
    ], dtype=bool)

    drv_020 = 2.0 * 0.20 / (1.0 + 0.20 ** 2)
    drv_030 = 2.0 * 0.30 / (1.0 + 0.30 ** 2)
    ax_b.axhline(drv_020, color="#0284c7", ls=":", lw=1.25, alpha=0.75, zorder=1.5,
                 label=r"Driver ($\varepsilon=0.20$)")
    ax_b.axhline(drv_030, color="#be185d", ls=":", lw=1.25, alpha=0.70, zorder=1.5,
                 label=r"Driver ($\varepsilon=0.30$)")

    # Converged 3D SAE (l_max=31, eps=0.20) SER circularity across H17-H25
    sae31 = [r for r in deep_diag["pillar_b_3d_sae_lmax_convergence_ladder"]["lmax_ladder_eps000_020"] if r["l_max"] == 31][0]
    sae_qs = [17, 19, 21, 23, 25]
    sae_ev = np.array([q * H1_EV for q in sae_qs])
    sae_s3 = np.array([abs(sae31["harmonics_hann"][f"H{q}"]["S3_over_S0"]) for q in sae_qs])
    ax_b.plot(sae_ev, sae_s3, "o:", color="#0f766e", mfc="white", mew=1.45,
              lw=1.7, ms=5.4, zorder=4.8, label=r"3D SAE ($\varepsilon=0.20$)")

    ax_b.plot(ev_all, s3_020_k0, "D--", color="#d97706", mfc="#fef3c7", mew=1.35,
              lw=1.65, ms=5.2, zorder=4, label=r"$K_{\max}=0$ ($\varepsilon=0.20$)")
    ax_b.plot(ev_all, s3_020_full, "s-", color="#0284c7", lw=1.80, ms=5.0, zorder=5,
              label=r"Full 6D ($\varepsilon=0.20$)")
    ax_b.plot(ev_all, s3_030, "o-", color="#be185d", lw=1.95, ms=5.4, zorder=5.5,
              label=r"Full 6D ($\varepsilon=0.30$)")
    ax_b.plot(ev_all[valid_045], s3_045[valid_045], "^--", color="#64748b", mfc="white", mew=1.35,
              lw=1.5, ms=5.2, zorder=4.5, label=r"Full 6D ($\varepsilon=0.45$)")

    # Basis-stable 100-155 eV DER band-integrated net circularity (112-ch +0.430, 293-ch +0.427)
    s3_band_293 = deep_diag["pillar_a_and_c_existing_6d_audit_and_stokes"]["hann"]["band_integrated_stokes"]["DER_100_155"]["293ch_full_eps020"]["continuous"]["net_S3_over_S0"]
    ax_b.plot([100.0, 154.0], [s3_band_293, s3_band_293], "-", color="#111827", lw=2.3, zorder=6.2,
              label=r"112/293-ch band (0.43)")

    ax_b.set_xlim(49.0, 155.0)
    ax_b.set_ylim(-0.02, 1.02)
    ax_b.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax_b.set_xlabel(r"Photon energy $\hbar\Omega$ (eV)", labelpad=4.0)
    ax_b.set_ylabel(r"Harmonic circularity $|S_3|/S_0$", labelpad=4.0)
    ax_b.xaxis.set_major_locator(mticker.MultipleLocator(20))
    ax_b.xaxis.set_minor_locator(mticker.MultipleLocator(5))
    ax_b.tick_params(top=True, right=True, which="both")
    ax_b.grid(True, which="major", ls=":", lw=0.6, color="#cbd5e1", alpha=0.75)

    # 8 items -> exact 4-row x 2-col height matching leg_a to 0.00 pt!
    leg_b = ax_b.legend(
        loc="lower left", bbox_to_anchor=(0.0, 1.035, 1.0, 0.30), mode="expand",
        ncol=2, fontsize=10.0, handlelength=1.60, handletextpad=0.30,
        columnspacing=0.45, borderpad=0.30, labelspacing=0.20, **LEGEND_STYLE,
    )
    leg_b.get_frame().set_linewidth(0.85)

    fig.text(0.014, 0.982, "(a)", fontsize=15.0, fontweight="bold", va="top", ha="left")
    fig.text(0.504, 0.982, "(b)", fontsize=15.0, fontweight="bold", va="top", ha="left")

    pdf_path = os.path.join(out_dir, "fig4_scattering_circularity.pdf")
    png_path = os.path.join(out_dir, "fig4_scattering_circularity.png")
    fig.savefig(pdf_path)
    fig.savefig(png_path, dpi=220)
    plt.close(fig)
    return w_in, h_in, pdf_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=DEFAULT_DATA_ROOT)
    ap.add_argument("--sae-dir", default=DEFAULT_SAE_DIR)
    ap.add_argument("--out-dir", default=os.path.join(ROOT, "paper", "figures"))
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    odd_harms = list(range(17, 51, 2))
    d112 = os.path.join(args.data_root, "6d_ellip_vel_112ch_I090")
    d293 = os.path.join(args.data_root, "6d_ellip_vel_293ch_I090")

    full_ds = load_dataset(glob.glob(os.path.join(d112, "he6d_*_full_eps*.csv")), odd_harms)
    vee0_ds = load_dataset(glob.glob(os.path.join(d112, "he6d_*_vee0_eps*.csv")), odd_harms)
    kmax0_ds = load_dataset(glob.glob(os.path.join(d112, "he6d_*_kmax0_eps*.csv")), odd_harms)
    conv293_ds = load_dataset(glob.glob(os.path.join(d293, "he6d_*_full_eps*.csv")), odd_harms)
    sae_files = glob.glob(os.path.join(args.sae_dir, "sae_8cyc_lmax12_eps*.csv"))
    sae_ds = load_dataset(sae_files, odd_harms) if sae_files else {}

    semiclass_res = json.load(open(os.path.join(ROOT, "results", "semiclassical_2e_ellip_predictions.json")))
    deep_diag = json.load(open(DEEP_DIAG_JSON))

    eps_arr = sorted(full_ds.keys())
    harm_fits = []
    for hn in odd_harms:
        y0 = full_ds[eps_arr[0]]["harms"][hn]["yield"]
        yn = [full_ds[e]["harms"][hn]["yield"] / max(y0, 1e-300) for e in eps_arr]
        a, eh = fit_gaussian_alpha(eps_arr, yn)
        harm_fits.append({
            "harmonic": hn, "energy_ev": hn * H1_EV, "alpha": a, "eps_half": eh,
            "rel_yields": {f"{e:.2f}": yn[i] for i, e in enumerate(eps_arr)},
        })

    ek0 = sorted(kmax0_ds.keys())
    kmax0_fits = []
    for hn in odd_harms:
        y0 = kmax0_ds[ek0[0]]["harms"][hn]["yield"]
        yn = [kmax0_ds[e]["harms"][hn]["yield"] / max(y0, 1e-300) for e in ek0]
        a, eh = fit_gaussian_alpha(ek0, yn)
        kmax0_fits.append({"harmonic": hn, "energy_ev": hn * H1_EV, "alpha": a, "eps_half": eh})

    alpha_ser = float(np.mean([h["alpha"] for h in harm_fits if 17 <= h["harmonic"] <= 23]))
    alpha_der = float(np.mean([h["alpha"] for h in harm_fits if h["harmonic"] in (33, 35, 43, 45, 47)]))

    f2 = make_fig2_spectra(full_ds, vee0_ds, args.out_dir)
    f3 = make_fig3_cooperative_law(full_ds, sae_ds, kmax0_ds, conv293_ds, semiclass_res,
                                   harm_fits, kmax0_fits, alpha_ser, alpha_der, args.out_dir)
    f4 = make_fig4_scattering_circularity(full_ds, kmax0_ds, semiclass_res, deep_diag, harm_fits, args.out_dir)

    summary = {
        "cooperative_law_metrics": {
            "alpha_SER_mean_H17_H23": alpha_ser,
            "alpha_DER_clean_mean": alpha_der,
            "alpha_ratio": alpha_der / alpha_ser,
        },
        "harmonic_table": harm_fits,
    }
    with open(os.path.join(args.out_dir, "prl_metrics_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print(f"Generated Fig. 2 -> {f2[2]} ({f2[0]:.2f}x{f2[1]:.2f} in)")
    print(f"Generated Fig. 3 -> {f3[2]} ({f3[0]:.2f}x{f3[1]:.2f} in)")
    print(f"Generated Fig. 4 -> {f4[2]} ({f4[0]:.2f}x{f4[1]:.2f} in)")
    print(f"Metrics: alpha_SER={alpha_ser:.3f}, alpha_DER={alpha_der:.3f}, ratio={alpha_der/alpha_ser:.3f}")


if __name__ == "__main__":
    main()
