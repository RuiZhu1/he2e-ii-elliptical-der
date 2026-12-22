#!/usr/bin/env python3
"""
Exact, audit-verified implementation of the observables and diagnostics proposed in
M. F. Ciappina's technical research note:
  "Ellipticity-resolved spectroscopy of correlated two-electron recollision"
  (MainElliptical.pdf, 14 Dec 2026)

Evaluated on our existing full-6D velocity-gauge LineShine exploratory dataset at
lambda = 400 nm, I0 = 0.90e15 W/cm^2 (8-cycle sin^2 pulse):
  - 112ch Full 6D (lmax=3, Lmax=4, Nr=448, dt=0.010): 11-point eps scan [0.00..0.50]
  - 112ch Monopole K_max=0 (lmax=3, Lmax=4, Nr=448, dt=0.010): eps = 0.00, 0.20, 0.30
  - 293ch Full 6D (lmax=4, Lmax=6, Nr=448, dt=0.005): basis-sensitivity check at eps = 0.00, 0.20
  - 52ch LINEAR_Z (lmax=4, Lmax=6, Nr=512, dt=0.010 vs 0.005): dt-vs-lmax & Nyquist isolation

All conventions follow MainElliptical.pdf exactly:
  - Eq. (3):     E(t) = E0 f(t)/sqrt(1+eps^2) [x cos(wt) + eps y sin(wt)]
  - Eq. (9):     A_j(Omega; eps) = int dt w(t) ddot{d}_j(t; eps) exp(+i Omega t)
  - Eq. (10):    Y_q(eps) = int_{B_q} dOmega (|A_x|^2 + |A_y|^2), R_q = Y_q/Y_q(0)
  - Eq. (11):    ln R_q(eps) = -beta_q eps^2 - gamma_q eps^4 + ...
  - Eqs. (14-17): J_ij = int_{B_q} A_i^* A_j dOmega,
                  S0 = Jxx+Jyy, S1 = Jxx-Jyy, S2 = 2 Re Jxy, S3 = 2 Im Jxy,
                  P_q = sqrt(S1^2 + S2^2 + S3^2) / S0
  - Eq. (19):    chi_bar_q = [int_{B_q} A_x^(0)* A_y^(1) dOmega] / [int_{B_q} |A_x^(0)|^2 dOmega]
                 satisfying S2/S0 = 2 eps Re(chi_bar_q) + O(eps^3),
                            S3/S0 = 2 eps Im(chi_bar_q) + O(eps^3).
"""

import json
import os
import subprocess
import xml.etree.ElementTree as ET
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Patch

BASE = "/home/marcelo-group/Desktop/he2e-iii-entanglement"
DIR_112 = os.path.join(BASE, "results/lineshine_real/6d_ellip_vel_112ch_I090")
DIR_293 = os.path.join(BASE, "results/lineshine_real/6d_ellip_vel_293ch_I090")
DIR_LINZ = os.path.join(BASE, "results/lineshine_real/6d_vel_verdict_linz")
OUT_JSON = os.path.join(BASE, "results/lineshine_real/marcelo_mainelliptical_audit.json")
OUT_PDF = os.path.join(BASE, "figures/fig_marcelo_mainelliptical_diagnostics.pdf")
OUT_PNG = os.path.join(BASE, "figures/fig_marcelo_mainelliptical_diagnostics.png")

HA_TO_EV = 27.211386245988
OMEGA_AU = 0.11390838
T0_AU = 2.0 * np.pi / OMEGA_AU
HW_EV = OMEGA_AU * HA_TO_EV  # 3.099605 eV
E0_AU = 0.160141
UP_AU = E0_AU**2 / (4.0 * OMEGA_AU**2)
UP_EV = UP_AU * HA_TO_EV     # 13.445 eV

# Experimental / NIST ionization potentials (MainElliptical.pdf reference)
IP1_EV = 24.58738
IP2_EV = 54.41776
I0_EV = IP1_EV + IP2_EV      # 79.005 eV

# Grid He+(1s) energy on the exact Nr=448, dr=0.16 Kato-cusp Numerov radial grid
E_HEP_GRID_HA = -2.004026
IP2_GRID_EV = -E_HEP_GRID_HA * HA_TO_EV  # 54.532 eV

# Monochromatic (CW) cutoff references (MainElliptical.pdf Eqs. 7-8)
EC_HE_SER_CW = IP1_EV + 3.17 * UP_EV
EC_HEP_SER_CW = IP2_EV + 3.17 * UP_EV
EC_DER_12_CW = I0_EV + 4.70 * UP_EV
EC_DER_13_CW = I0_EV + 5.55 * UP_EV

QC_HE_SER_CW = EC_HE_SER_CW / HW_EV
QC_HEP_SER_CW = EC_HEP_SER_CW / HW_EV
QC_DER_12_CW = EC_DER_12_CW / HW_EV
QC_DER_13_CW = EC_DER_13_CW / HW_EV


def compute_finite_pulse_cutoffs(t, ax):
    """Compute exact 1D classical 8-cycle sin^2 pulse return cutoffs for SER, 1+2, and 1+3
    directly from the actual vector potential A_x(t) recorded in the TDSE CSV."""
    # Subsample slightly to ~2750 points (~344 pts/cycle) for fast exact root finding
    step = max(1, len(t) // 2800)
    ts = t[::step]
    As = ax[::step]
    # alpha(t) = int_0^t A(tau) dtau (trapezoidal)
    dt_arr = np.diff(ts)
    alpha = np.zeros_like(ts)
    alpha[1:] = np.cumsum(0.5 * (As[:-1] + As[1:]) * dt_arr)

    # For each return index jr, solve alpha(t_r) - alpha(t_i) - A(t_i)*(t_r - t_i) = 0 for t_i < t_r
    best_ser = 0.0
    best_12 = 0.0
    best_13 = 0.0
    best_13_meta = {}

    for jr in range(20, len(ts)):
        tr = ts[jr]
        Ar = As[jr]
        alr = alpha[jr]
        ti = ts[:jr]
        Ai = As[:jr]
        ali = alpha[:jr]
        disp = (alr - ali) - Ai * (tr - ti)
        # Find sign changes in disp (excluding trivial endpoints near t_i -> t_r)
        s = np.sign(disp)
        changes = np.where((s[:-1] * s[1:] < 0) & ((tr - ti[:-1]) > 0.12 * T0_AU))[0]
        if len(changes) == 0:
            continue
        returns = []
        for idx in changes:
            d0, d1 = disp[idx], disp[idx + 1]
            frac = -d0 / (d1 - d0)
            t_ion = ti[idx] + frac * (ti[idx + 1] - ti[idx])
            A_ion = Ai[idx] + frac * (Ai[idx + 1] - Ai[idx])
            ek = 0.5 * (Ar - A_ion) ** 2
            tau_cyc = (tr - t_ion) / T0_AU
            returns.append((tau_cyc, ek, t_ion))
        if not returns:
            continue
        # Sort by excursion time tau (first return = shortest, then 2nd, 3rd)
        returns.sort(key=lambda x: x[0])
        eks_1 = [x[1] for x in returns if x[0] <= 1.0]
        eks_2 = [x[1] for x in returns if 1.0 < x[0] <= 1.5]
        eks_3 = [x[1] for x in returns if 1.5 < x[0] <= 2.1]
        if eks_1:
            e1 = max(eks_1)
            if e1 > best_ser:
                best_ser = e1
            if eks_2:
                e12 = e1 + max(eks_2)
                if e12 > best_12:
                    best_12 = e12
            if eks_3:
                e3_item = max([x for x in returns if 1.5 < x[0] <= 2.1], key=lambda x: x[1])
                e1_item = max([x for x in returns if x[0] <= 1.0], key=lambda x: x[1])
                e13 = e1_item[1] + e3_item[1]
                if e13 > best_13:
                    best_13 = e13
                    best_13_meta = {
                        "t_r_cyc": float(tr / T0_AU),
                        "t_i1_cyc": float(e1_item[2] / T0_AU),
                        "t_i2_cyc": float(e3_item[2] / T0_AU),
                    }

    ec_ser = IP1_EV + best_ser * HA_TO_EV
    ec_12 = I0_EV + best_12 * HA_TO_EV
    ec_13 = I0_EV + best_13 * HA_TO_EV
    return {
        "max_ek_ser_Up": float(best_ser / UP_AU),
        "max_ek_12_Up": float(best_12 / UP_AU),
        "max_ek_13_Up": float(best_13 / UP_AU),
        "Ec_SER_eV": float(ec_ser),
        "Ec_12_eV": float(ec_12),
        "Ec_13_eV": float(ec_13),
        "qc_SER": float(ec_ser / HW_EV),
        "qc_12": float(ec_12 / HW_EV),
        "qc_13": float(ec_13 / HW_EV),
        "argmax_13": best_13_meta,
    }


def load_spectrum(csv_path, half_width=0.5, linear_z=False):
    """Load time-domain dipole acceleration and compute A_x(Omega), A_y(Omega)
    strictly using Eq. (9): integral w(t) (-acc_j(t)) exp(+i Omega t) dt."""
    data = np.loadtxt(csv_path, delimiter=",", skiprows=1)
    t = data[:, 0]
    ax_vec = data[:, 3] if linear_z else data[:, 1]
    ex = data[:, 6] if linear_z else data[:, 4]
    ey = np.zeros_like(ex) if linear_z else data[:, 5]
    # d(t) = -<r1+r2>, so ddot{d}_j = -acc_j
    ddx = -data[:, 15] if linear_z else -data[:, 13]
    ddy = np.zeros_like(ddx) if linear_z else -data[:, 14]
    p_ii_max = float(np.max(data[:, 21])) if data.shape[1] > 21 else None
    dt = t[1] - t[0]
    n = len(t)

    # Smooth Hann^2 window identical across all ellipticities (Eq. 9)
    u = np.linspace(0.0, 1.0, n)
    w = np.sin(np.pi * u) ** 4

    # Zero-pad 4x for crisp harmonic-bin integration without changing window
    nfft = 1 << int(np.ceil(np.log2(n * 4)))
    freqs_au = 2.0 * np.pi * np.fft.rfftfreq(nfft, d=dt)
    q_axis = freqs_au / OMEGA_AU
    dw = freqs_au[1] - freqs_au[0]

    # np.fft.rfft computes sum f(t) exp(-i Omega t),
    # so exp(+i Omega t) integral is dt * np.conj(rfft(w * f, nfft))
    Ax = dt * np.conj(np.fft.rfft(w * ddx, n=nfft))
    Ay = dt * np.conj(np.fft.rfft(w * ddy, n=nfft))

    # Driver helicity sign check at q=1
    Ex_f = dt * np.conj(np.fft.rfft(w * ex, n=nfft))
    Ey_f = dt * np.conj(np.fft.rfft(w * ey, n=nfft))
    m1 = (q_axis >= 0.5) & (q_axis <= 1.5)
    jxx_d = float(np.sum(np.abs(Ex_f[m1]) ** 2) * dw)
    jyy_d = float(np.sum(np.abs(Ey_f[m1]) ** 2) * dw)
    jxy_d = complex(np.sum(np.conj(Ex_f[m1]) * Ey_f[m1]) * dw)
    s3_s0_driver = (2.0 * jxy_d.imag) / (jxx_d + jyy_d + 1e-300)

    # Residual pulse area |int E dt|
    area_ex = float(abs(np.trapezoid(ex, t)) if hasattr(np, "trapezoid") else abs(np.trapz(ex, t)))
    area_ey = float(abs(np.trapezoid(ey, t)) if hasattr(np, "trapezoid") else abs(np.trapz(ey, t)))

    # High-frequency numerical floor (q in [80, 110], 248-341 eV)
    m_floor = (q_axis >= 80.0) & (q_axis <= 110.0)
    bw = 2.0 * half_width * OMEGA_AU
    floor_s0_bin = float(np.median(np.abs(Ax[m_floor]) ** 2 + np.abs(Ay[m_floor]) ** 2)) * bw
    floor_jxx_bin = float(np.median(np.abs(Ax[m_floor]) ** 2)) * bw
    floor_jyy_bin = float(np.median(np.abs(Ay[m_floor]) ** 2)) * bw

    return {
        "t": t,
        "ax_vec": ax_vec,
        "q_axis": q_axis,
        "dw": dw,
        "Ax": Ax,
        "Ay": Ay,
        "s3_s0_driver": s3_s0_driver,
        "pulse_area_max": max(area_ex, area_ey),
        "floor_bin": floor_s0_bin,
        "floor_jxx_bin": floor_jxx_bin,
        "floor_jyy_bin": floor_jyy_bin,
        "peak_p_ii": p_ii_max,
    }


def eval_bin_observables(spec, q_list, half_width=0.5):
    q_axis = spec["q_axis"]
    dw = spec["dw"]
    Ax = spec["Ax"]
    Ay = spec["Ay"]
    out = {}
    for q in q_list:
        m = (q_axis >= q - half_width) & (q_axis <= q + half_width)
        jxx = float(np.sum(np.abs(Ax[m]) ** 2) * dw)
        jyy = float(np.sum(np.abs(Ay[m]) ** 2) * dw)
        jxy = complex(np.sum(np.conj(Ax[m]) * Ay[m]) * dw)
        s0 = jxx + jyy
        s1 = jxx - jyy
        s2 = 2.0 * jxy.real
        s3 = 2.0 * jxy.imag
        p = float(np.sqrt(s1**2 + s2**2 + s3**2) / (s0 + 1e-300))
        # Local odd-to-even contrast around harmonic q (checks destructive interference dips)
        m_lo = (q_axis >= q - 1.0 - half_width) & (q_axis <= q - 1.0 + half_width)
        m_hi = (q_axis >= q + 1.0 - half_width) & (q_axis <= q + 1.0 + half_width)
        y_even = 0.5 * (
            float(np.sum(np.abs(Ax[m_lo]) ** 2 + np.abs(Ay[m_lo]) ** 2) * dw)
            + float(np.sum(np.abs(Ax[m_hi]) ** 2 + np.abs(Ay[m_hi]) ** 2) * dw)
        )
        odd_even = s0 / (y_even + 1e-300)
        out[q] = {
            "Y": s0,
            "Jxx": jxx,
            "Jyy": jyy,
            "S0": s0,
            "S1": s1,
            "S2": s2,
            "S3": s3,
            "S2_S0": s2 / (s0 + 1e-300),
            "S3_S0": s3 / (s0 + 1e-300),
            "P": p,
            "odd_even_ratio": float(odd_even),
        }
    return out


def compute_chi_q(spec0, spec_eps, eps, q_list, half_width=0.5):
    """Eq. (19): chi_bar_q = [int_{B_q} A_x^(0)* (A_y(eps)/eps) dOmega] / [int_{B_q} |A_x^(0)|^2 dOmega]."""
    q_axis = spec0["q_axis"]
    dw = spec0["dw"]
    Ax0 = spec0["Ax"]
    Ay_e = spec_eps["Ay"]
    chi = {}
    for q in q_list:
        m = (q_axis >= q - half_width) & (q_axis <= q + half_width)
        num = complex(np.sum(np.conj(Ax0[m]) * (Ay_e[m] / eps)) * dw)
        den = float(np.sum(np.abs(Ax0[m]) ** 2) * dw)
        val = num / (den + 1e-300)
        chi[q] = {
            "re": float(val.real),
            "im": float(val.imag),
            "abs": float(abs(val)),
            "arg_deg": float(np.degrees(np.angle(val))),
        }
    return chi


def fit_beta_multi(eps_arr, R_arr):
    """Fit ln R(eps) = -beta eps^2 across eps <= 0.10, 0.15, 0.20, plus quartic fit eps <= 0.25."""
    out = {}
    for emax in (0.10, 0.15, 0.20):
        m = (eps_arr > 0) & (eps_arr <= emax + 1e-9)
        x = eps_arr[m] ** 2
        y = np.log(np.maximum(R_arr[m], 1e-300))
        out[f"lin_{int(round(emax*100)):03d}"] = float(-np.dot(x, y) / np.dot(x, x))
    m2 = (eps_arr > 0) & (eps_arr <= 0.25 + 1e-9)
    x2 = eps_arr[m2] ** 2
    y2 = np.log(np.maximum(R_arr[m2], 1e-300))
    X = np.column_stack([-x2, -(x2**2)])
    coeff, *_ = np.linalg.lstsq(X, y2, rcond=None)
    out["q4_025_beta"] = float(coeff[0])
    out["q4_025_gamma"] = float(coeff[1])
    return out


def load_model_meta(json_path, spec_eps0, dt_val):
    d = json.load(open(json_path))
    e_gs = float(d["imag_final_energy"])
    ip1_grid = (-e_gs - (-E_HEP_GRID_HA)) * HA_TO_EV
    i0_grid = -e_gs * HA_TO_EV
    lmax = int(d["lmax"])
    dr = float(d["dr"])
    omega_cent = lmax * (lmax + 1) / (2.0 * dr * dr)
    return {
        "n_chan": int(d["n_chan"]),
        "lmax": lmax,
        "Lmax": int(d["Lmax"]),
        "Nr": int(d["Nr"]),
        "dr": dr,
        "dt": float(dt_val),
        "grid_elements": int(d["n_chan"]) * int(d["Nr"]) ** 2,
        "E_gs_Ha": e_gs,
        "Ip1_grid_eV": float(ip1_grid),
        "I0_grid_eV": float(i0_grid),
        "qc_12_grid_cw": float((i0_grid + 4.70 * UP_EV) / HW_EV),
        "qc_13_grid_cw": float((i0_grid + 5.55 * UP_EV) / HW_EV),
        "final_norm_eps0": float(d["final_norm"]),
        "ionization_loss_pct_eps0": float((1.0 - float(d["final_norm"])) * 100.0),
        "peak_p_ii_eps0": spec_eps0["peak_p_ii"],
        "final_exch_residual_eps0": float(d["final_exch_residual"]),
        "omega_cent_au": float(omega_cent),
        "dt_omega_cent": float(dt_val * omega_cent),
        "nyquist_safe": bool(dt_val * omega_cent < np.pi),
    }


def check_pdf_panel_alignment(pdf_path, tol_pt=0.5):
    """Verify exact horizontal (a)-(b), (c)-(d) and vertical (a)-(c), (b)-(d) alignment."""
    out = subprocess.check_output(["pdftotext", "-bbox", pdf_path, "-"], text=True)
    xml_root = ET.fromstring(out)
    ns = {"x": "http://www.w3.org/1999/xhtml"}
    coords = {}
    for w in xml_root.findall(".//x:word", ns):
        if w.text in ("(a)", "(b)", "(c)", "(d)") and w.text not in coords:
            coords[w.text] = (float(w.attrib["xMin"]), float(w.attrib["yMin"]))
    dy_top = abs(coords["(a)"][1] - coords["(b)"][1])
    dy_bot = abs(coords["(c)"][1] - coords["(d)"][1])
    dx_lft = abs(coords["(a)"][0] - coords["(c)"][0])
    dx_rgt = abs(coords["(b)"][0] - coords["(d)"][0])
    max_err = max(dy_top, dy_bot, dx_lft, dx_rgt)
    print(f"Panel (a)-(d) PDF alignment check: max drift = {max_err:.2f} pt "
          f"(top={dy_top:.2f}, bot={dy_bot:.2f}, left={dx_lft:.2f}, right={dx_rgt:.2f})")
    assert max_err <= tol_pt, f"Panel alignment drift {max_err:.2f} pt exceeds {tol_pt} pt!"


def main():
    eps_full = [0.00, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50]
    q_odd = list(range(13, 53, 2))  # H13 .. H51 (40.3 eV .. 158.1 eV)

    print("Loading 112ch Full 6D ellipticity scan (11 points, lmax=3, Lmax=4, dt=0.010)...")
    spec_112 = {}
    for e in eps_full:
        tag = f"{int(round(e * 100)):03d}"
        spec_112[e] = load_spectrum(os.path.join(DIR_112, f"he6d_vel_112ch_I090_full_eps{tag}.csv"))

    print("Loading 293ch Full 6D basis-sensitivity check (lmax=4, Lmax=6, dt=0.005; eps=0.00, 0.20)...")
    spec_293 = {
        0.00: load_spectrum(os.path.join(DIR_293, "he6d_vel_293ch_I090_full_eps000.csv")),
        0.20: load_spectrum(os.path.join(DIR_293, "he6d_vel_293ch_I090_full_eps020.csv")),
    }

    print("Loading 112ch Monopole K_max=0 controls (lmax=3, Lmax=4, dt=0.010; eps=0.00, 0.20, 0.30)...")
    spec_k0 = {
        0.00: load_spectrum(os.path.join(DIR_112, "he6d_vel_112ch_I090_kmax0_eps000.csv")),
        0.20: load_spectrum(os.path.join(DIR_112, "he6d_vel_112ch_I090_kmax0_eps020.csv")),
        0.30: load_spectrum(os.path.join(DIR_112, "he6d_vel_112ch_I090_kmax0_eps030.csv")),
    }

    # Exact 8-cycle finite-pulse classical cutoffs directly from the recorded A_x(t) waveform
    fp_cut = compute_finite_pulse_cutoffs(spec_112[0.00]["t"], spec_112[0.00]["ax_vec"])
    print(f"8-cycle sin^2 finite-pulse classical cutoffs: "
          f"SER = {fp_cut['Ec_SER_eV']:.2f} eV (q={fp_cut['qc_SER']:.2f}), "
          f"1+2 = {fp_cut['Ec_12_eV']:.2f} eV (q={fp_cut['qc_12']:.2f}), "
          f"1+3 = {fp_cut['Ec_13_eV']:.2f} eV (q={fp_cut['qc_13']:.2f})")

    # Model-specific metadata & Sec. 6 ground-state / ionization / Nyquist diagnostics
    meta_112 = load_model_meta(os.path.join(DIR_112, "he6d_vel_112ch_I090_full_eps000.json"), spec_112[0.00], 0.010)
    meta_k0 = load_model_meta(os.path.join(DIR_112, "he6d_vel_112ch_I090_kmax0_eps000.json"), spec_k0[0.00], 0.010)
    meta_293 = load_model_meta(os.path.join(DIR_293, "he6d_vel_293ch_I090_full_eps000.json"), spec_293[0.00], 0.005)

    # Isolate dt=0.010 vs dt=0.005 at fixed lmax=4, Lmax=6 (52ch LINEAR_Z)
    dt_audit = {}
    p52_010 = os.path.join(DIR_LINZ, "he3d_vel_52ch_Nr512_I090.csv")
    p52_005 = os.path.join(DIR_LINZ, "he3d_vel_52ch_Nr512_dt005_I090.csv")
    if os.path.exists(p52_010) and os.path.exists(p52_005):
        s52_010 = load_spectrum(p52_010, linear_z=True)
        s52_005 = load_spectrum(p52_005, linear_z=True)
        o52_010 = eval_bin_observables(s52_010, q_odd, 0.50)
        o52_005 = eval_bin_observables(s52_005, q_odd, 0.50)
        dt_audit = {
            "floor_dt010": s52_010["floor_bin"],
            "floor_dt005": s52_005["floor_bin"],
            "floor_ratio_dt010_over_dt005": s52_010["floor_bin"] / (s52_005["floor_bin"] + 1e-300),
            "H19_yield_ratio_dt010_over_dt005": o52_010[19]["Y"] / (o52_005[19]["Y"] + 1e-300),
            "max_rel_diff_H13_H35_pct": float(max(
                abs(o52_010[q]["Y"] / (o52_005[q]["Y"] + 1e-300) - 1.0) * 100.0
                for q in range(13, 37, 2)
            )),
            "dt_omega_cent_dt010": float(0.010 * 20.0 / (2.0 * 0.16**2)),
            "dt_omega_cent_dt005": float(0.005 * 20.0 / (2.0 * 0.16**2)),
        }
        print(f"52ch dt isolation (lmax=4): H19 ratio={dt_audit['H19_yield_ratio_dt010_over_dt005']:.4f} "
              f"(max H13-H35 diff {dt_audit['max_rel_diff_H13_H35_pct']:.2f}%), "
              f"high-q floor drop factor = {dt_audit['floor_ratio_dt010_over_dt005']:.2e}")

    # Driver helicity sanity check
    drv_s3_020 = spec_112[0.20]["s3_s0_driver"]
    drv_expected = 2 * 0.20 / (1 + 0.20**2)
    print(f"Driver helicity check (eps=0.20): S3/S0 = {drv_s3_020:+.10f} vs theory = {drv_expected:+.10f}")

    # Evaluate bin-integrated observables
    obs_112 = {e: eval_bin_observables(spec_112[e], q_odd, 0.50) for e in eps_full}
    obs_112_narrow = {e: eval_bin_observables(spec_112[e], q_odd, 0.35) for e in [0.00, 0.05, 0.10, 0.15, 0.20, 0.25]}
    obs_293 = {e: eval_bin_observables(spec_293[e], q_odd, 0.50) for e in [0.00, 0.20]}
    obs_k0 = {e: eval_bin_observables(spec_k0[e], q_odd, 0.50) for e in [0.00, 0.20, 0.30]}

    # Complex linear transverse response chi_bar_q (Eq. 19) + Richardson eps -> 0 extrapolation
    chi_005 = compute_chi_q(spec_112[0.00], spec_112[0.05], 0.05, q_odd, 0.50)
    chi_010 = compute_chi_q(spec_112[0.00], spec_112[0.10], 0.10, q_odd, 0.50)
    chi_005_narrow = compute_chi_q(spec_112[0.00], spec_112[0.05], 0.05, q_odd, 0.35)

    eps_arr = np.array(eps_full)
    floor_112_000 = spec_112[0.00]["floor_bin"]
    floor_293_020 = spec_293[0.20]["floor_bin"]
    floor_293_jyy_020 = spec_293[0.20]["floor_jyy_bin"]

    results = {
        "meta": {
            "I0_Wcm2": 0.90e15,
            "lambda_nm": 400.0,
            "pulse": "8-cycle sin^2 zero-area vector potential",
            "hw_eV": HW_EV,
            "Up_eV": UP_EV,
            "cutoffs_cw": {
                "Ec_He_SER_eV": EC_HE_SER_CW,
                "Ec_Hep_SER_eV": EC_HEP_SER_CW,
                "Ec_DER_12_eV": EC_DER_12_CW,
                "Ec_DER_13_eV": EC_DER_13_CW,
                "qc_He_SER": QC_HE_SER_CW,
                "qc_Hep_SER": QC_HEP_SER_CW,
                "qc_DER_12": QC_DER_12_CW,
                "qc_DER_13": QC_DER_13_CW,
            },
            "cutoffs_8cycle_finite_pulse": fp_cut,
            "models": {
                "112ch_full": meta_112,
                "112ch_kmax0": meta_k0,
                "293ch_full_sensitivity": meta_293,
            },
            "dt_isolation_52ch_linz": dt_audit,
            "driver_S3_S0_eps020": drv_s3_020,
            "driver_S3_S0_theory": drv_expected,
            "max_pulse_area_112_au": float(max(spec_112[e]["pulse_area_max"] for e in eps_full)),
            "floor_bin_112_eps000": floor_112_000,
            "floor_bin_293_eps020": floor_293_020,
            "floor_jyy_bin_293_eps020": floor_293_jyy_020,
            "convention": "MainElliptical.pdf Eq.(9) exp(+i Omega t), Eqs.(14)-(19)",
        },
        "harmonics": {},
    }

    print("\n" + "=" * 134)
    print(f"{'q':>3} {'E(eV)':>6} | {'O/E0':>5} {'SNR293':>7} | "
          f"{'b112_f15':>8} {'b112_20':>7} {'bK0_20':>7} {'b293_20':>7} | "
          f"{'|chi|':>6} {'|chiR|':>6} {'arg':>6} | "
          f"{'S3_112':>7} {'S3_K0':>7} {'S3_293':>7} {'P293':>5}")
    print("-" * 134)

    for q in q_odd:
        y0_112 = obs_112[0.00][q]["Y"]
        R_112 = np.array([obs_112[e][q]["Y"] / y0_112 for e in eps_full])
        snr_112_arr = np.array([obs_112[e][q]["Y"] / (spec_112[e]["floor_bin"] + 1e-300) for e in eps_full])
        fits_112 = fit_beta_multi(eps_arr, R_112)

        y0_n = obs_112_narrow[0.00][q]["Y"]
        R_n = np.array([obs_112_narrow[e][q]["Y"] / y0_n for e in [0.00, 0.05, 0.10, 0.15, 0.20, 0.25]])
        fits_n = fit_beta_multi(np.array([0.00, 0.05, 0.10, 0.15, 0.20, 0.25]), R_n)

        # Apples-to-apples secants at eps=0.20 (and eps=0.30 for strict same-basis 112ch)
        b112_20 = float(-np.log(max(obs_112[0.20][q]["Y"] / y0_112, 1e-300)) / (0.20**2))
        b112_30 = float(-np.log(max(obs_112[0.30][q]["Y"] / y0_112, 1e-300)) / (0.30**2))
        b293_20 = float(-np.log(max(obs_293[0.20][q]["Y"] / obs_293[0.00][q]["Y"], 1e-300)) / (0.20**2))
        bk0_20 = float(-np.log(max(obs_k0[0.20][q]["Y"] / obs_k0[0.00][q]["Y"], 1e-300)) / (0.20**2))
        bk0_30 = float(-np.log(max(obs_k0[0.30][q]["Y"] / obs_k0[0.00][q]["Y"], 1e-300)) / (0.30**2))

        # Richardson eps -> 0 extrapolation for chi_bar_q from (0.05, 0.10)
        c5 = complex(chi_005[q]["re"], chi_005[q]["im"])
        c10 = complex(chi_010[q]["re"], chi_010[q]["im"])
        c_rich = (4.0 * c5 - c10) / 3.0
        chi_rich = {
            "re": float(c_rich.real),
            "im": float(c_rich.imag),
            "abs": float(abs(c_rich)),
            "arg_deg": float(np.degrees(np.angle(c_rich))),
        }

        eps_half = None
        for idx in range(len(eps_full) - 1):
            if R_112[idx] >= 0.5 and R_112[idx + 1] < 0.5:
                y_a, y_b = np.log(R_112[idx]), np.log(R_112[idx + 1])
                frac = (np.log(0.5) - y_a) / (y_b - y_a)
                eps_half = float(eps_full[idx] + frac * (eps_full[idx + 1] - eps_full[idx]))
                break

        s3_112 = obs_112[0.20][q]["S3_S0"]
        s3_112_030 = obs_112[0.30][q]["S3_S0"]
        s3_293 = obs_293[0.20][q]["S3_S0"]
        s3_k0 = obs_k0[0.20][q]["S3_S0"]
        s3_k0_030 = obs_k0[0.30][q]["S3_S0"]
        p_293 = obs_293[0.20][q]["P"]
        p_112 = obs_112[0.20][q]["P"]
        oe0_112 = obs_112[0.00][q]["odd_even_ratio"]
        oe20_293 = obs_293[0.20][q]["odd_even_ratio"]
        snr_293_s0 = obs_293[0.20][q]["S0"] / (floor_293_020 + 1e-300)
        snr_293_jyy = obs_293[0.20][q]["Jyy"] / (floor_293_jyy_020 + 1e-300)

        results["harmonics"][str(q)] = {
            "q": q,
            "E_eV": q * HW_EV,
            "Y0_112": y0_112,
            "Y0_293": obs_293[0.00][q]["Y"],
            "Y0_k0": obs_k0[0.00][q]["Y"],
            "Y0_k0_over_full_112": obs_k0[0.00][q]["Y"] / (y0_112 + 1e-300),
            "SNR_112_by_eps": [float(v) for v in snr_112_arr],
            "SNR_S0_eps020_293": float(snr_293_s0),
            "SNR_Jyy_eps020_293": float(snr_293_jyy),
            "odd_even_112_eps000": oe0_112,
            "odd_even_293_eps020": oe20_293,
            "interference_dip_112": bool(oe0_112 < 0.5),
            "R_112": [float(v) for v in R_112],
            "beta_112_fits": fits_112,
            "beta_112_lin015_bin035": fits_n["lin_015"],
            "beta_112_2pt_020": b112_20,
            "beta_112_2pt_030": b112_30,
            "beta_k0_2pt_020": bk0_20,
            "beta_k0_2pt_030": bk0_30,
            "beta_293_2pt_020": b293_20,
            "eps_half_112": eps_half,
            "chi_005": chi_005[q],
            "chi_010": chi_010[q],
            "chi_richardson_0": chi_rich,
            "chi_005_bin035": chi_005_narrow[q],
            "eq19_S3_check_005": {
                "from_chi": 2.0 * 0.05 * chi_005[q]["im"],
                "direct": obs_112[0.05][q]["S3_S0"],
            },
            "S3_S0_eps020_112": s3_112,
            "S3_S0_eps030_112": s3_112_030,
            "S3_S0_eps020_k0": s3_k0,
            "S3_S0_eps030_k0": s3_k0_030,
            "S3_S0_eps020_293": s3_293,
            "S2_S0_eps020_293": obs_293[0.20][q]["S2_S0"],
            "P_eps020_112": p_112,
            "P_eps020_293": p_293,
        }

        print(
            f"{q:3d} {q*HW_EV:6.1f} | {oe0_112:5.2f} {snr_293_s0:7.1e} | "
            f"{fits_112['lin_015']:8.1f} {b112_20:7.1f} {bk0_20:7.1f} {b293_20:7.1f} | "
            f"{chi_005[q]['abs']:6.2f} {chi_rich['abs']:6.2f} {chi_005[q]['arg_deg']:+6.1f} | "
            f"{s3_112:+7.3f} {s3_k0:+7.3f} {s3_293:+7.3f} {p_293:5.3f}"
        )

    with open(OUT_JSON, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved audit JSON -> {OUT_JSON}")

    # =========================================================================
    # Build APS/AIP publication-grade 4-panel diagnostic figure
    #   - Title-free crisp bold (a)-(d) aligned to 0.00 pt (row & col)
    #   - Uniform 2-row external top legends with zero overhang & zero occlusion
    #   - Strict same-basis (112ch) callouts + honest lmax=3 vs 4 sensitivity
    #   - Floor-masked SNR < 10 pixels in Panel (a) + 8-cycle cutoffs
    # =========================================================================
    plt.rcParams.update({
        "text.usetex": True,
        "font.family": "serif",
        "font.serif": ["Computer Modern Roman"],
        "axes.labelsize": 10.0,
        "axes.titlesize": 11.5,
        "xtick.labelsize": 9.0,
        "ytick.labelsize": 9.0,
        "legend.fontsize": 8.5,
        "axes.linewidth": 0.9,
        "lines.linewidth": 1.65,
        "pdf.fonttype": 42,
    })

    C = {
        "blue": "#0072B2",
        "red": "#D55E00",
        "green": "#009E73",
        "purple": "#7c3aed",
        "orange": "#d97706",
        "slate": "#475569",
        "crimson": "#b91c1c",
    }

    fig = plt.figure(figsize=(10.8, 8.5), dpi=220)
    gs = GridSpec(2, 2, figure=fig, wspace=0.36, hspace=0.62)

    q_arr = np.array(q_odd, dtype=float)
    dip_mask = np.array([results["harmonics"][str(q)]["interference_dip_112"] for q in q_odd], dtype=bool)
    qc_12_fp = fp_cut["qc_12"]
    qc_13_fp = fp_cut["qc_13"]

    leg_kw = dict(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        frameon=True,
        framealpha=0.98,
        facecolor="#fafafa",
        edgecolor="#d4d4d4",
        fontsize=8.5,
        borderpad=0.26,
        handlelength=1.35,
        handletextpad=0.32,
        columnspacing=0.62,
    )

    def add_boundaries(ax, y_pos=0.96, va="top"):
        ax.axvspan(QC_HEP_SER_CW, qc_12_fp, color="#fef3c7", alpha=0.22, zorder=0)
        ax.axvspan(qc_12_fp, qc_13_fp, color="#fee2e2", alpha=0.34, zorder=0)
        ax.axvspan(qc_13_fp, 52.0, color="#f1f5f9", alpha=0.55, zorder=0)
        pill = dict(boxstyle="round,pad=0.10", facecolor="white", edgecolor="none", alpha=0.88)
        for qc, lbl, col, ls, dx, ha in [
            (QC_HE_SER_CW, r"He", C["slate"], ":", -0.35, "right"),
            (QC_HEP_SER_CW, r"$\mathrm{He}^+$", C["purple"], ":", -0.35, "right"),
            (qc_12_fp, r"$1\!+\!2$", C["orange"], "--", -0.35, "right"),
            (qc_13_fp, r"$1\!+\!3$", C["crimson"], "-.", 0.35, "left"),
        ]:
            ax.axvline(qc, color=col, linestyle=ls, linewidth=1.05, alpha=0.88, zorder=1)
            ax.text(qc + dx, y_pos, lbl, transform=ax.get_xaxis_transform(),
                    rotation=90, va=va, ha=ha, fontsize=7.8, color=col, bbox=pill, zorder=6)

    # -------------------------------------------------------------------------
    # Panel (a): 112ch Normalized Map log10 R_q(eps) with SNR < 10 Floor Mask
    # -------------------------------------------------------------------------
    sub_a = gs[0, 0].subgridspec(1, 2, width_ratios=[1.0, 0.048], wspace=0.045)
    ax_a = fig.add_subplot(sub_a[0, 0])
    cax_a = fig.add_subplot(sub_a[0, 1])

    R_mat = np.array([results["harmonics"][str(q)]["R_112"] for q in q_odd])
    SNR_mat = np.array([results["harmonics"][str(q)]["SNR_112_by_eps"] for q in q_odd])
    logR_masked = np.ma.masked_where(SNR_mat < 10.0, np.log10(np.clip(R_mat, 1e-6, 2.0)))

    cmap_a = plt.get_cmap("magma").copy()
    cmap_a.set_bad(color="#cbd5e1", alpha=1.0)
    im = ax_a.pcolormesh(
        q_arr, eps_arr, logR_masked.T,
        shading="nearest", cmap=cmap_a, vmin=-4.5, vmax=0.15, rasterized=True
    )
    # Hatch SNR < 10 floor-withheld cells explicitly
    for iq, q in enumerate(q_odd):
        for ie, ev in enumerate(eps_full):
            if SNR_mat[iq, ie] < 10.0:
                ax_a.add_patch(plt.Rectangle(
                    (q - 1.0, ev - 0.025), 2.0, 0.05,
                    facecolor="none", edgecolor="#475569", hatch="////", lw=0.45, zorder=3
                ))

    q_hw, e_hw = [], []
    for q in q_odd:
        eh = results["harmonics"][str(q)]["eps_half_112"]
        if eh is not None and not results["harmonics"][str(q)]["interference_dip_112"]:
            q_hw.append(q)
            e_hw.append(eh)
    l_hw, = ax_a.plot(q_hw, e_hw, "o-", color="#38bdf8", markersize=4.2, linewidth=1.75,
                      markeredgecolor="#0f172a", markeredgewidth=0.55, zorder=5,
                      label=r"Half-width $\varepsilon_{1/2}(q)$ (112ch)")

    l_12 = ax_a.axvline(qc_12_fp, color="#fde68a", ls="--", lw=1.15, alpha=0.95,
                        label=r"8-cyc $1\!+\!2$ ($45.8\omega$)")
    l_13 = ax_a.axvline(qc_13_fp, color="#fca5a5", ls="-.", lw=1.15, alpha=0.95,
                        label=r"8-cyc $1\!+\!3$ ($48.6\omega$)")
    ax_a.axvline(QC_HE_SER_CW, color="#e2e8f0", ls=":", lw=1.0, alpha=0.9)
    ax_a.axvline(QC_HEP_SER_CW, color="#ddd6fe", ls=":", lw=1.0, alpha=0.9)
    ax_a.text(QC_HE_SER_CW - 0.4, 0.47, r"He", color="#f8fafc", fontsize=7.8,
              va="top", ha="right", rotation=90)
    ax_a.text(QC_HEP_SER_CW - 0.4, 0.47, r"$\mathrm{He}^+$", color="#ede9fe", fontsize=7.8,
              va="top", ha="right", rotation=90)

    cbar = fig.colorbar(im, cax=cax_a)
    cbar.set_label(r"$\log_{10} R_q(\varepsilon)$", fontsize=9.8)
    cbar.ax.tick_params(labelsize=8.8)
    ax_a.set_xlabel(r"Harmonic order $q$")
    ax_a.set_ylabel(r"Driver ellipticity $\varepsilon$")
    ax_a.set_xlim(12, 52)
    ax_a.set_ylim(0.0, 0.50)

    p_mask = Patch(facecolor="#cbd5e1", edgecolor="#475569", hatch="////",
                   label=r"Withheld ($\mathrm{SNR}<10$)")
    ax_a_hdr = fig.add_subplot(gs[0, 0], frameon=False)
    ax_a_hdr.tick_params(labelcolor="none", top=False, bottom=False, left=False, right=False)
    ax_a_hdr.grid(False)
    a_handles = [l_hw, p_mask, l_12, l_13]
    ax_a_hdr.legend(
        a_handles, [h.get_label() for h in a_handles],
        ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.02),
        frameon=True, framealpha=0.95, facecolor="#1f2238", edgecolor="#555a77",
        labelcolor="white", fontsize=8.5, borderpad=0.26, handlelength=1.35,
        handletextpad=0.32, columnspacing=0.60,
    )
    ax_a_hdr.set_title(r"\textbf{(a)}", loc="left", fontsize=12.0, pad=44)

    # -------------------------------------------------------------------------
    # Panel (b): Curvature / Secant Decay — Strict Same-Basis 112ch vs 293ch
    # -------------------------------------------------------------------------
    ax_b = fig.add_subplot(gs[0, 1])
    add_boundaries(ax_b, y_pos=0.04, va="bottom")
    b112_fit = np.array([results["harmonics"][str(q)]["beta_112_fits"]["lin_015"] for q in q_odd])
    b112_20 = np.array([results["harmonics"][str(q)]["beta_112_2pt_020"] for q in q_odd])
    bk0_20 = np.array([results["harmonics"][str(q)]["beta_k0_2pt_020"] for q in q_odd])
    b293_20 = np.array([results["harmonics"][str(q)]["beta_293_2pt_020"] for q in q_odd])

    ax_b.axhline(0.0, color="#64748b", lw=0.75, ls=":")
    ax_b.plot(q_arr, b112_20, "s-", color=C["blue"], lw=1.75, ms=4.5, zorder=5,
              label=r"112ch Full ($\varepsilon\!=\!0.20$ sec.)")
    ax_b.plot(q_arr, b112_fit, ":", color="#38bdf8", lw=1.35, alpha=0.95, zorder=3,
              label=r"112ch Full (fit $\varepsilon\!\leq\!0.15$)")
    ax_b.plot(q_arr, bk0_20, "^-", color=C["green"], lw=1.7, ms=4.6, zorder=4,
              label=r"112ch $K_{\max}\!=\!0$ ($\varepsilon\!=\!0.20$)")
    ax_b.plot(q_arr, b293_20, "o--", color=C["red"], lw=1.45, ms=4.2, alpha=0.88, zorder=4,
              label=r"293ch ($\ell_{\max}\!=\!4$ check)")

    # Mark 112ch eps=0 interference dips with open diamonds on x-axis baseline
    ax_b.plot(q_arr[dip_mask], np.full(np.sum(dip_mask), -26.0), "d", ms=4.2,
              mfc="white", mec=C["slate"], mew=0.9, zorder=6)

    # Strict same-basis 112ch lateral-repulsion steepening at H33-H35
    ax_b.annotate(
        r"\textbf{Same-basis 112ch} ($k\!\geq\!1$):" "\n"
        r"H33: $40\!\to\!81$, H35: $39\!\to\!68$",
        xy=(33.0, b112_20[q_odd.index(33)]), xytext=(13.2, 152.0),
        fontsize=8.2, color=C["blue"], ha="left", va="center", zorder=7,
        arrowprops=dict(arrowstyle="->", color=C["blue"], lw=1.1, shrinkB=4),
        bbox=dict(boxstyle="round,pad=0.20", facecolor="white", edgecolor="#93c5fd", alpha=0.96),
    )

    ax_b.set_xlim(12, 52)
    ax_b.set_ylim(-32, 185)
    ax_b.set_xlabel(r"Harmonic order $q$")
    ax_b.set_ylabel(r"$\beta_q$ or $-\ln R_q(0.20)/0.20^2$")
    ax_b.grid(True, alpha=0.24, ls="--")
    ax_b.legend(ncol=2, **leg_kw)
    ax_b.set_title(r"\textbf{(b)}", loc="left", fontsize=12.0, pad=44)

    # -------------------------------------------------------------------------
    # Panel (c): Complex Linear Transverse Response chi_bar_q (112ch, Eq. 19)
    # -------------------------------------------------------------------------
    ax_c = fig.add_subplot(gs[1, 0])
    add_boundaries(ax_c, y_pos=0.96, va="top")
    chi_abs = np.array([results["harmonics"][str(q)]["chi_005"]["abs"] for q in q_odd])
    chi_rich_abs = np.array([results["harmonics"][str(q)]["chi_richardson_0"]["abs"] for q in q_odd])
    chi_arg = np.array([results["harmonics"][str(q)]["chi_005"]["arg_deg"] for q in q_odd])

    l1, = ax_c.plot(q_arr, chi_abs, "o-", color=C["blue"], lw=1.8, ms=4.5, zorder=5,
                    label=r"$|\overline{\chi}_q|$ (112ch, $\varepsilon\!=\!0.05$)")
    l2, = ax_c.plot(q_arr, chi_rich_abs, "x--", color="#38bdf8", lw=1.25, ms=4.2, alpha=0.9, zorder=4,
                    label=r"$|\overline{\chi}_q|$ ($\varepsilon\!\to\!0$ Rich.)")
    ax_c.set_xlim(12, 52)
    ax_c.set_ylim(0, 8.2)
    ax_c.set_xlabel(r"Harmonic order $q$")
    ax_c.set_ylabel(r"Linear response $|\overline{\chi}_q|$", color=C["blue"])
    ax_c.tick_params(axis="y", colors=C["blue"])
    ax_c.grid(True, alpha=0.24, ls="--")

    ax_c2 = ax_c.twinx()
    l3, = ax_c2.plot(q_arr, chi_arg, "d-", color=C["crimson"], lw=1.45, ms=4.0, alpha=0.88, zorder=4,
                     label=r"$\arg(\overline{\chi}_q)$ (deg, right)")
    ax_c2.axhline(0.0, color=C["crimson"], ls=":", lw=0.8, alpha=0.45)
    ax_c2.set_ylim(-205, 225)
    ax_c2.set_yticks([-180, -90, 0, 90, 180])
    ax_c2.set_ylabel(r"Phase $\arg(\overline{\chi}_q)$ (deg)", color=C["crimson"])
    ax_c2.tick_params(axis="y", colors=C["crimson"])
    ax_c2.grid(False)

    # Flag H37 denominator interference dip explicitly (MainElliptical.pdf Eq. 10/18 warning)
    ax_c.annotate(
        r"H37: $\varepsilon\!=\!0$ dip" "\n" r"in $A_x^{(0)}$ (O/E $= 0.09$)",
        xy=(37, chi_abs[q_odd.index(37)]), xytext=(13.4, 3.55),
        fontsize=8.1, color=C["slate"], ha="left", va="center", zorder=7,
        arrowprops=dict(arrowstyle="->", color=C["slate"], lw=1.05, shrinkB=4),
        bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="#cbd5e1", alpha=0.96),
    )

    lines_c = [l1, l2, l3]
    ax_c.legend(lines_c, [l.get_label() for l in lines_c], ncol=2, **leg_kw)
    ax_c.set_title(r"\textbf{(c)}", loc="left", fontsize=12.0, pad=44)

    # -------------------------------------------------------------------------
    # Panel (d): Stokes Circularity S3/S0 at eps=0.20 (Same-Basis + Sensitivity)
    # -------------------------------------------------------------------------
    ax_d = fig.add_subplot(gs[1, 1])
    add_boundaries(ax_d, y_pos=0.04, va="bottom")
    s3_112 = np.array([results["harmonics"][str(q)]["S3_S0_eps020_112"] for q in q_odd])
    s3_k0 = np.array([results["harmonics"][str(q)]["S3_S0_eps020_k0"] for q in q_odd])
    s3_293 = np.array([results["harmonics"][str(q)]["S3_S0_eps020_293"] for q in q_odd])

    ax_d.axhline(0.0, color="#0f172a", lw=0.85, ls="-", alpha=0.6)
    ax_d.axhline(drv_s3_020, color=C["slate"], lw=1.0, ls=":", alpha=0.85,
                 label=rf"Driver $S_3/S_0 = {drv_s3_020:+.2f}$")
    ax_d.plot(q_arr, s3_112, "s-", color=C["blue"], lw=1.75, ms=4.5, zorder=5,
              label=r"112ch Full ($\varepsilon\!=\!0.20$)")
    ax_d.plot(q_arr, s3_k0, "^-", color=C["green"], lw=1.7, ms=4.6, zorder=4,
              label=r"112ch $K_{\max}\!=\!0$ ($\varepsilon\!=\!0.20$)")
    ax_d.plot(q_arr, s3_293, "o--", color=C["red"], lw=1.45, ms=4.2, alpha=0.88, zorder=4,
              label=r"293ch ($\ell_{\max}\!=\!4$ check)")

    # Strict same-basis 112ch K_max=0 vs Full 6D suppression at H43
    ax_d.annotate(
        r"\textbf{Same-basis 112ch} ($k\!\geq\!1$):" "\n"
        rf"H43: ${s3_k0[q_odd.index(43)]:+.2f}\!\to\!{s3_112[q_odd.index(43)]:+.2f}$",
        xy=(43, s3_k0[q_odd.index(43)]), xytext=(13.2, 0.88),
        fontsize=8.2, color=C["green"], ha="left", va="center", zorder=7,
        arrowprops=dict(arrowstyle="->", color=C["green"], lw=1.1, shrinkB=4),
        bbox=dict(boxstyle="round,pad=0.19", facecolor="white", edgecolor="#6ee7b7", alpha=0.96),
    )
    # Honest basis-sensitivity callout at H49 (no overclaimed helicity flip)
    ax_d.annotate(
        r"$\ell_{\max}\!=\!3$ vs $4$:" "\n"
        rf"H49: ${s3_112[q_odd.index(49)]:+.2f}$ vs ${s3_293[q_odd.index(49)]:+.2f}$",
        xy=(49, s3_293[q_odd.index(49)]), xytext=(32.2, -0.84),
        fontsize=8.0, color=C["crimson"], ha="left", va="center", zorder=7,
        arrowprops=dict(arrowstyle="->", color=C["crimson"], lw=1.05, shrinkB=4),
        bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="#fca5a5", alpha=0.96),
    )

    ax_d.set_xlim(12, 52)
    ax_d.set_ylim(-1.14, 1.16)
    ax_d.set_xlabel(r"Harmonic order $q$")
    ax_d.set_ylabel(r"Harmonic circularity $S_3/S_0$")
    ax_d.grid(True, alpha=0.24, ls="--")
    ax_d.legend(ncol=2, **leg_kw)
    ax_d.set_title(r"\textbf{(d)}", loc="left", fontsize=12.0, pad=44)

    fig.subplots_adjust(left=0.075, right=0.955, top=0.88, bottom=0.075)
    os.makedirs(os.path.dirname(OUT_PDF), exist_ok=True)
    fig.savefig(OUT_PDF, bbox_inches="tight")
    fig.savefig(OUT_PNG, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved diagnostic figure -> {OUT_PDF} and {OUT_PNG}")
    check_pdf_panel_alignment(OUT_PDF)


if __name__ == "__main__":
    main()
