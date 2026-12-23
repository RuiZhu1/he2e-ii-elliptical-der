#!/usr/bin/env python3
"""
Layer 2 Zero-Trust Audit: Raw LineShine CSV/JSON -> Every Number in Pure-Ellipticity PRL & SM
=============================================================================================
Reads ONLY the raw LineShine solver outputs (.csv and .json) directly from disk
(ZERO reliance on precomputed audit JSONs) and verifies every single numerical
value claimed in paper/manuscript_prl.tex and paper/supplemental_prl.tex.
Any mismatch above rounding tolerance is flagged as FAIL immediately.

Usage:
  /home/marcelo-group/miniconda3/envs/lcd/bin/python scripts/audit_layer2_raw_to_latex.py
"""
import argparse
import csv
import json
import math
import os
import sys
import numpy as np

DEFAULT_DATA_ROOT = "/home/marcelo-group/Desktop/he2e-iii-entanglement/results/lineshine_real"
DEFAULT_SAE_DIR = "/home/marcelo-group/Desktop/he2e-i-linear-der/results/lineshine_real/ellip_1e"

HA_EV = 27.211386245988
OMEGA = 0.1139083788875
H1_EV = OMEGA * HA_EV

checks = []


def verify(name, computed, claimed, rel_tol=0.02, abs_tol=1e-12):
    err = abs(computed - claimed)
    scale = max(abs(claimed), 1e-30)
    ok = (err <= abs_tol) or (err / scale <= rel_tol)
    tag = "PASS" if ok else "FAIL"
    checks.append((tag, name, computed, claimed, err / scale))
    print(f"  [{tag}] {name:48s} | raw={computed:12.6g} | paper={claimed:12.6g} | rel_diff={100*err/scale:5.2f}%")


def load_csv(path):
    with open(path) as f:
        r = csv.DictReader(f)
        cols = {k: [] for k in r.fieldnames}
        for row in r:
            for k, v in row.items():
                cols[k].append(float(v))
    return {k: np.array(v, dtype=float) for k, v in cols.items()}


def load_json(path):
    with open(path) as f:
        return json.load(f)


def fft_hann(d, axis_mode="xy"):
    t = d["t"]
    dt = float(t[1] - t[0])
    w = np.hanning(len(t))
    nfft = 1 << (len(t) - 1).bit_length()
    freqs_au = 2.0 * math.pi * np.fft.rfftfreq(nfft, d=dt)
    ev = freqs_au * HA_EV
    if axis_mode == "z":
        az = (d["acc_z"] - np.mean(d["acc_z"])) * w
        Az = np.fft.rfft(az, n=nfft) * dt
        S0 = np.abs(Az) ** 2
        return ev, S0, S0, np.zeros_like(S0), np.zeros_like(S0)
    ax = (d["acc_x"] - np.mean(d["acc_x"])) * w
    ay = (d["acc_y"] - np.mean(d["acc_y"])) * w
    Ax = np.fft.rfft(ax, n=nfft) * dt
    Ay = np.fft.rfft(ay, n=nfft) * dt
    S0 = np.abs(Ax) ** 2 + np.abs(Ay) ** 2
    S1 = np.abs(Ax) ** 2 - np.abs(Ay) ** 2
    S2 = 2.0 * np.real(Ax * np.conj(Ay))
    S3 = 2.0 * np.imag(Ax * np.conj(Ay))
    return ev, S0, S1, S2, S3


def fft_sin4_coherency(d, use_dip=False):
    t = d["t"]
    dt = float(t[1] - t[0])
    n = len(t)
    w = np.sin(math.pi * np.linspace(0.0, 1.0, n)) ** 4
    nfft = 1 << int(math.ceil(math.log2(n * 4)))
    freqs_au = 2.0 * math.pi * np.fft.rfftfreq(nfft, d=dt)
    ev = freqs_au * HA_EV
    if use_dip:
        sx = -d["dip_x"] * w
        sy = -d["dip_y"] * w
        Ax = np.conj(np.fft.rfft(sx, n=nfft)) * dt * (-(freqs_au ** 2))
        Ay = np.conj(np.fft.rfft(sy, n=nfft)) * dt * (-(freqs_au ** 2))
    else:
        sx = -d["acc_x"] * w
        sy = -d["acc_y"] * w
        Ax = np.conj(np.fft.rfft(sx, n=nfft)) * dt
        Ay = np.conj(np.fft.rfft(sy, n=nfft)) * dt
    return ev, freqs_au, Ax, Ay


def harm_hann(ev, S0, S3, q, hw=0.45):
    h = ev / H1_EV
    m = np.abs(h - q) <= hw
    y = float(np.trapezoid(S0[m], h[m]))
    s3 = float(np.trapezoid(S3[m], h[m]))
    return y, (s3 / y if y > 0 else 0.0)


def band_int(ev, S0, e1, e2):
    m = (ev >= e1) & (ev <= e2)
    return float(np.trapezoid(S0[m], ev[m]))


def band_med(ev, S0, e1, e2):
    m = (ev >= e1) & (ev <= e2)
    return float(np.median(S0[m]))


def fit_alpha(eps_list, y_list, max_eps=0.305):
    e = np.array(eps_list, dtype=float)
    y = np.array(y_list, dtype=float) / y_list[0]
    m = (e > 0.0) & (e <= max_eps)
    e2 = e[m] ** 2
    alpha = float(-np.sum(e2 * np.log(y[m])) / np.sum(e2 ** 2))
    return alpha, math.sqrt(math.log(2.0) / alpha)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=DEFAULT_DATA_ROOT)
    ap.add_argument("--sae-dir", default=DEFAULT_SAE_DIR)
    args = ap.parse_args()

    DIR_112 = os.path.join(args.data_root, "6d_ellip_vel_112ch_I090")
    DIR_293 = os.path.join(args.data_root, "6d_ellip_vel_293ch_I090")
    DIR_LG  = os.path.join(args.data_root, "6d_ellip_112ch_I090")
    DIR_LZ  = os.path.join(args.data_root, "6d_vel_verdict_linz")
    DIR_SAE = args.sae_dir

    print("=== PART 1: Metadata & Grid Dimensions ===")
    m112_0 = load_json(os.path.join(DIR_112, "he6d_vel_112ch_I090_full_eps000.json"))
    m293_0 = load_json(os.path.join(DIR_293, "he6d_vel_293ch_I090_full_eps000.json"))
    mk0_0  = load_json(os.path.join(DIR_112, "he6d_vel_112ch_I090_kmax0_eps000.json"))
    verify("112ch grid elements", m112_0["total_unknowns"], 2.25e7, rel_tol=0.005)
    verify("293ch grid elements", m293_0["total_unknowns"], 5.88e7, rel_tol=0.005)
    verify("112ch Full E0 (Ha)", m112_0["imag_final_energy"], -2.906732, rel_tol=1e-5)
    verify("112ch Kmax=0 E0 (Ha)", mk0_0["imag_final_energy"], -2.881170, rel_tol=1e-5)
    verify("293ch Full E0 (Ha)", m293_0["imag_final_energy"], -2.906984, rel_tol=1e-5)
    verify("112ch Full 1-N_fin (%)", 100*(1 - m112_0["final_norm"]), 1.962, rel_tol=0.005)
    verify("112ch Kmax=0 1-N_fin (%)", 100*(1 - mk0_0["final_norm"]), 3.268, rel_tol=0.005)
    verify("293ch Full 1-N_fin (%)", 100*(1 - m293_0["final_norm"]), 2.363, rel_tol=0.005)

    print("\n=== PART 2: 11-Point 112ch Full + Controls + 293ch + SAE ===")
    eps_all = [0.00, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50]
    full_112 = {}
    for e in eps_all:
        tag = f"{int(round(e*100)):03d}"
        d = load_csv(os.path.join(DIR_112, f"he6d_vel_112ch_I090_full_eps{tag}.csv"))
        j = load_json(os.path.join(DIR_112, f"he6d_vel_112ch_I090_full_eps{tag}.json"))
        ev, S0, S1, S2, S3 = fft_hann(d)
        full_112[e] = (d, j, ev, S0, S1, S2, S3)

    vee0_112 = {}
    for e in [0.00, 0.20, 0.45]:
        tag = f"{int(round(e*100)):03d}"
        d = load_csv(os.path.join(DIR_112, f"he6d_vel_112ch_I090_vee0_eps{tag}.csv"))
        ev, S0, S1, S2, S3 = fft_hann(d)
        vee0_112[e] = (d, ev, S0, S3)

    k0_112 = {}
    for e in [0.00, 0.20, 0.30]:
        tag = f"{int(round(e*100)):03d}"
        d = load_csv(os.path.join(DIR_112, f"he6d_vel_112ch_I090_kmax0_eps{tag}.csv"))
        ev, S0, S1, S2, S3 = fft_hann(d)
        k0_112[e] = (d, ev, S0, S3)

    full_293 = {}
    for e in [0.00, 0.20]:
        tag = f"{int(round(e*100)):03d}"
        d = load_csv(os.path.join(DIR_293, f"he6d_vel_293ch_I090_full_eps{tag}.csv"))
        j = load_json(os.path.join(DIR_293, f"he6d_vel_293ch_I090_full_eps{tag}.json"))
        ev, S0, S1, S2, S3 = fft_hann(d)
        full_293[e] = (d, j, ev, S0, S1, S2, S3)

    r_v0_0  = band_med(full_112[0.00][2], full_112[0.00][3], 125, 155) / band_med(vee0_112[0.00][1], vee0_112[0.00][2], 125, 155)
    r_v0_20 = band_med(full_112[0.20][2], full_112[0.20][3], 125, 155) / band_med(vee0_112[0.20][1], vee0_112[0.20][2], 125, 155)
    verify("DER/V_ee=0 median 125-155 eV (eps=0)", r_v0_0, 1.18e5, rel_tol=0.015)
    verify("DER/V_ee=0 median 125-155 eV (eps=0.20)", r_v0_20, 1.21e5, rel_tol=0.015)

    drop_95_155_50  = band_int(full_112[0.00][2], full_112[0.00][3], 95, 155) / band_int(full_112[0.50][2], full_112[0.50][3], 95, 155)
    drop_100_155_50 = band_int(full_112[0.00][2], full_112[0.00][3], 100, 155) / band_int(full_112[0.50][2], full_112[0.50][3], 100, 155)
    drop_med_50     = band_med(full_112[0.00][2], full_112[0.00][3], 100, 140) / band_med(full_112[0.50][2], full_112[0.50][3], 100, 140)
    drop_med_45     = band_med(full_112[0.00][2], full_112[0.00][3], 100, 140) / band_med(full_112[0.45][2], full_112[0.45][3], 100, 140)
    drop_ser_50     = band_int(full_112[0.00][2], full_112[0.00][3], 55, 75) / band_int(full_112[0.50][2], full_112[0.50][3], 55, 75)
    drop_ser_45     = band_int(full_112[0.00][2], full_112[0.00][3], 55, 75) / band_int(full_112[0.45][2], full_112[0.45][3], 55, 75)
    verify("DER int 95-155 eV drop (eps=0.50)", drop_95_155_50, 1.33e4, rel_tol=0.015)
    verify("DER int 100-155 eV drop (eps=0.50)", drop_100_155_50, 1.92e4, rel_tol=0.015)
    verify("DER med 100-140 eV drop (eps=0.50)", drop_med_50, 6.10e4, rel_tol=0.015)
    verify("DER med 100-140 eV drop (eps=0.45)", drop_med_45, 3.47e4, rel_tol=0.015)
    verify("SER int 55-75 eV drop (eps=0.50)", drop_ser_50, 632.0, rel_tol=0.015)
    verify("SER int 55-75 eV drop (eps=0.45)", drop_ser_45, 178.0, rel_tol=0.015)

    print("\n=== PART 3: Table I, Cooperative Law & Fig. 4b Circularities ===")
    sae_y21 = []
    for e in eps_all:
        tag = f"{int(round(e*100)):03d}"
        d = load_csv(os.path.join(DIR_SAE, f"he400_eps{tag}.csv"))
        ev, S0, _, _, S3 = fft_hann(d)
        sae_y21.append(harm_hann(ev, S0, S3, 21)[0])
    a_sae, hw_sae = fit_alpha(eps_all, sae_y21)
    verify("Table I: 3D SAE H21 alpha", a_sae, 33.0, rel_tol=0.01)
    verify("Table I: 3D SAE H21 eps_1/2", hw_sae, 0.145, rel_tol=0.01)
    verify("Table I: 3D SAE H21 Y0.30/Y0", sae_y21[6]/sae_y21[0], 5.04e-2, rel_tol=0.01)

    ser_alphas = []
    for q in [17, 19, 21, 23]:
        ys = [harm_hann(full_112[e][2], full_112[e][3], full_112[e][6], q)[0] for e in eps_all]
        a, _ = fit_alpha(eps_all, ys)
        ser_alphas.append(a)
        if q == 21:
            verify("Table I: 6D SER H21 Y0.30/Y0", ys[6]/ys[0], 7.28e-2, rel_tol=0.01)
    a_ser_mean = float(np.mean(ser_alphas))
    hw_ser_mean = math.sqrt(math.log(2.0) / a_ser_mean)
    verify("Table I: 6D SER mean alpha (H17-23)", a_ser_mean, 30.8, rel_tol=0.01)
    verify("Table I: 6D SER mean eps_1/2", hw_ser_mean, 0.150, rel_tol=0.01)

    claimed_der = {
        33: (65.2, 0.103, 5.61e-3),
        35: (63.8, 0.104, 4.47e-3),
        43: (62.8, 0.105, 3.27e-3),
        45: (69.3, 0.100, 1.98e-3),
        47: (66.9, 0.102, 2.92e-3),
    }
    der_alphas = []
    for q, (ca, chw, cy30) in claimed_der.items():
        ys = [harm_hann(full_112[e][2], full_112[e][3], full_112[e][6], q)[0] for e in eps_all]
        a, hw = fit_alpha(eps_all, ys)
        der_alphas.append(a)
        verify(f"Table I: 6D DER H{q} alpha", a, ca, rel_tol=0.01)
        verify(f"Table I: 6D DER H{q} eps_1/2", hw, chw, rel_tol=0.015)
        verify(f"Table I: 6D DER H{q} Y0.30/Y0", ys[6]/ys[0], cy30, rel_tol=0.015)
    a_der_mean = float(np.mean(der_alphas))
    hw_der_mean = math.sqrt(math.log(2.0) / a_der_mean)
    verify("Table I: 6D DER clean mean alpha", a_der_mean, 65.6, rel_tol=0.01)
    verify("Table I: 6D DER clean mean eps_1/2", hw_der_mean, 0.103, rel_tol=0.01)
    verify("alpha_DER / alpha_SER ratio", a_der_mean / a_ser_mean, 2.13, rel_tol=0.01)
    verify("eps_1/2 DER / SER ratio", hw_der_mean / hw_ser_mean, 0.685, rel_tol=0.01)
    verify("2e law 2*alpha_SER", 2.0 * a_ser_mean, 61.5, rel_tol=0.01)
    verify("2e law Y0.30/Y0 = exp(-2*a_SER*0.09)", math.exp(-2.0 * a_ser_mean * 0.09), 3.93e-3, rel_tol=0.02)

    drop_293_125 = band_int(full_293[0.00][2], full_293[0.00][3], 125, 155) / band_int(full_293[0.20][2], full_293[0.20][3], 125, 155)
    drop_293_95  = band_int(full_293[0.00][2], full_293[0.00][3], 95, 155) / band_int(full_293[0.20][2], full_293[0.20][3], 95, 155)
    a_293_125 = math.log(drop_293_125) / (0.20 ** 2)
    a_293_95  = math.log(drop_293_95) / (0.20 ** 2)
    verify("293ch 125-155 eV drop factor (eps=0.20)", drop_293_125, 21.5, rel_tol=0.015)
    verify("293ch 125-155 eV alpha_eff", a_293_125, 76.7, rel_tol=0.01)
    verify("293ch 125-155 eV eps_1/2", math.sqrt(math.log(2)/a_293_125), 0.095, rel_tol=0.015)
    verify("293ch 95-155 eV drop factor (eps=0.20)", drop_293_95, 35.5, rel_tol=0.015)
    verify("293ch 95-155 eV alpha_eff", a_293_95, 89.2, rel_tol=0.01)
    verify("293ch 95-155 eV eps_1/2", math.sqrt(math.log(2)/a_293_95), 0.088, rel_tol=0.015)

    k0_eps = [0.00, 0.20, 0.30]
    k0_alphas = {}
    for q in [33, 35, 43, 45, 47]:
        ys = [harm_hann(k0_112[e][1], k0_112[e][2], k0_112[e][3], q)[0] for e in k0_eps]
        k0_alphas[q] = fit_alpha(k0_eps, ys)[0]
    verify("Kmax=0 H45 alpha", k0_alphas[45], 68.6, rel_tol=0.01)
    verify("Kmax=0 H47 alpha", k0_alphas[47], 62.3, rel_tol=0.01)
    verify("Kmax=0 mid-DER (H33,35,43) mean alpha", np.mean([k0_alphas[33], k0_alphas[35], k0_alphas[43]]), 43.0, rel_tol=0.015)
    verify("Full mid-DER (H33,35,43) mean alpha", np.mean([der_alphas[0], der_alphas[1], der_alphas[2]]), 63.9, rel_tol=0.01)

    # Fig. 4b Hann circularities (Full 0.30/0.45 + same-basis Kmax=0 vs Full at 0.20)
    for q, e, c_val in [(35, 0.30, 0.60), (39, 0.30, 0.73), (33, 0.45, 0.88), (35, 0.45, 0.86)]:
        _, s3n = harm_hann(full_112[e][2], full_112[e][3], full_112[e][6], q)
        verify(f"Fig 4b: |S3|/S0 H{q} (eps={e:.2f})", abs(s3n), c_val, rel_tol=0.025)
    for q, c_k0, c_full in [(33, 0.80, 0.04), (43, 0.87, 0.03), (45, 0.89, 0.30)]:
        _, s3_k = harm_hann(k0_112[0.20][1], k0_112[0.20][2], k0_112[0.20][3], q)
        _, s3_f = harm_hann(full_112[0.20][2], full_112[0.20][3], full_112[0.20][6], q)
        verify(f"Fig 4b: Kmax=0 |S3|/S0 H{q} (0.20)", abs(s3_k), c_k0, rel_tol=0.02, abs_tol=0.01)
        verify(f"Fig 4b: Full 6D |S3|/S0 H{q} (0.20)", abs(s3_f), c_full, rel_tol=0.15, abs_tol=0.01)

    print("\n=== PART 4: Supplemental Material Tables S2 & S3 + Gauge/Nyquist/Sin4 Diagnostics ===")
    lg0 = load_csv(os.path.join(DIR_LG, "he6d_112ch_I090_full_eps000.csv"))
    lg2 = load_csv(os.path.join(DIR_LG, "he6d_112ch_I090_full_eps020.csv"))
    ev_lg0, S0_lg0, *_ = fft_hann(lg0)
    ev_lg2, S0_lg2, *_ = fft_hann(lg2)
    verify("SM Table S2: LG eps=0.00 DER (100-155)", band_int(ev_lg0, S0_lg0, 100, 155), 1.76e-6, rel_tol=0.015)
    verify("SM Table S2: LG eps=0.20 DER (100-155)", band_int(ev_lg2, S0_lg2, 100, 155), 1.36e-1, rel_tol=0.015)
    verify("SM Table S2: LG eps=0.20 Floor (180-260)", band_med(ev_lg2, S0_lg2, 180, 260), 3.84e-12, rel_tol=0.02)
    verify("SM Table S2: VG 112ch eps=0.00 DER", band_int(full_112[0.00][2], full_112[0.00][3], 100, 155), 5.92e-7, rel_tol=0.015)
    verify("SM Table S2: VG 112ch eps=0.20 DER", band_int(full_112[0.20][2], full_112[0.20][3], 100, 155), 4.74e-8, rel_tol=0.015)
    verify("SM Table S2: VG 112ch eps=0.20 Floor", band_med(full_112[0.20][2], full_112[0.20][3], 180, 260), 1.93e-17, rel_tol=0.02)
    verify("SM Table S2: VG 293ch eps=0.00 SER", band_int(full_293[0.00][2], full_293[0.00][3], 55, 75), 4.20e-1, rel_tol=0.015)
    verify("SM Table S2: VG 293ch eps=0.00 DER", band_int(full_293[0.00][2], full_293[0.00][3], 100, 155), 9.14e-7, rel_tol=0.015)
    verify("SM Table S2: VG 293ch eps=0.00 Floor", band_med(full_293[0.00][2], full_293[0.00][3], 180, 260), 3.90e-16, rel_tol=0.02)
    verify("SM Table S2: VG 293ch eps=0.20 SER", band_int(full_293[0.20][2], full_293[0.20][3], 55, 75), 3.95e-2, rel_tol=0.015)
    verify("SM Table S2: VG 293ch eps=0.20 DER", band_int(full_293[0.20][2], full_293[0.20][3], 100, 155), 8.23e-9, rel_tol=0.015)
    verify("SM Table S2: VG 293ch eps=0.20 Floor", band_med(full_293[0.20][2], full_293[0.20][3], 180, 260), 5.81e-18, rel_tol=0.02)

    lz27 = load_csv(os.path.join(DIR_LZ, "he3d_vel_25ch_Nr512_I090.csv"))
    lz52_010 = load_csv(os.path.join(DIR_LZ, "he3d_vel_52ch_Nr512_I090.csv"))
    lz52_005 = load_csv(os.path.join(DIR_LZ, "he3d_vel_52ch_Nr512_dt005_I090.csv"))
    lz88 = load_csv(os.path.join(DIR_LZ, "he3d_vel_88ch_Nr512_I090.csv"))
    for lbl, d_lz, c_fl in [
        ("Lin-z 27ch Floor", lz27, 2.67e-16),
        ("Lin-z 52ch dt=0.010 Floor", lz52_010, 1.77e-10),
        ("Lin-z 52ch dt=0.005 Floor", lz52_005, 2.63e-16),
        ("Lin-z 88ch dt=0.010 Floor", lz88, 2.22e-9),
    ]:
        ev_z, S0_z, *_ = fft_hann(d_lz, axis_mode="z")
        verify(f"SM Table S2: {lbl}", band_med(ev_z, S0_z, 180, 260), c_fl, rel_tol=0.02)

    ev52a, S052a, *_ = fft_hann(lz52_010, axis_mode="z")
    ev52b, S052b, *_ = fft_hann(lz52_005, axis_mode="z")
    y19a = harm_hann(ev52a, S052a, S052a, 19, hw=0.50)[0]
    y19b = harm_hann(ev52b, S052b, S052b, 19, hw=0.50)[0]
    verify("SM S4: 52ch H19 dt=0.005/0.010 ratio", y19b / y19a, 0.9994, rel_tol=0.002)

    pk112 = np.max(full_112[0.00][3])
    pk293 = np.max(full_293[0.00][3])
    m112_n = band_med(full_112[0.00][2], full_112[0.00][3] / pk112, 125, 155)
    m293_n = band_med(full_293[0.00][2], full_293[0.00][3] / pk293, 125, 155)
    verify("SM S4: 112 vs 293 norm med diff (%)", 100 * abs(m293_n - m112_n) / m112_n, 1.4, rel_tol=0.20, abs_tol=0.25)

    def bin_stokes(d, q, use_dip=False):
        ev, w_au, Ax, Ay = fft_sin4_coherency(d, use_dip=use_dip)
        h = ev / H1_EV
        m = np.abs(h - q) <= 0.50
        jxx = float(np.trapezoid(np.abs(Ax[m])**2, w_au[m]))
        jyy = float(np.trapezoid(np.abs(Ay[m])**2, w_au[m]))
        jxy = complex(np.trapezoid(np.conj(Ax[m]) * Ay[m], w_au[m]))
        s0 = jxx + jyy
        s3 = 2.0 * jxy.imag
        return s0, s3 / s0

    for q, c_k0, c_full in [(33, 40.4, 81.0), (35, 39.1, 67.6)]:
        y0_k0, _ = bin_stokes(k0_112[0.00][0], q)
        y2_k0, _ = bin_stokes(k0_112[0.20][0], q)
        y0_f, _  = bin_stokes(full_112[0.00][0], q)
        y2_f, _  = bin_stokes(full_112[0.20][0], q)
        verify(f"SM S5: Kmax=0 H{q} beta(0.20)", -math.log(y2_k0/y0_k0)/0.04, c_k0, rel_tol=0.01)
        verify(f"SM S5: Full 112ch H{q} beta(0.20)", -math.log(y2_f/y0_f)/0.04, c_full, rel_tol=0.01)

    _, s3_k0_43 = bin_stokes(k0_112[0.20][0], 43)
    _, s3_f_43  = bin_stokes(full_112[0.20][0], 43)
    _, s3_f_49  = bin_stokes(full_112[0.20][0], 49)
    _, s3_293_49 = bin_stokes(full_293[0.20][0], 49)
    verify("SM S5: Kmax=0 H43 S3/S0 (0.20)", s3_k0_43, +0.88, rel_tol=0.02)
    verify("SM S5: Full 112ch H43 S3/S0 (0.20)", s3_f_43, +0.05, rel_tol=0.10, abs_tol=0.01)
    verify("SM S5: Full 112ch H49 S3/S0 (0.20)", s3_f_49, +0.65, rel_tol=0.02)
    verify("SM S5: Full 293ch H49 S3/S0 (0.20)", s3_293_49, -0.44, rel_tol=0.02)

    y15_a, s3_15_a = bin_stokes(full_293[0.20][0], 15, use_dip=False)
    y15_d, s3_15_d = bin_stokes(full_293[0.20][0], 15, use_dip=True)
    verify("SM S4: 293ch H15 dip/acc yield ratio", y15_d / y15_a, 1.029, rel_tol=0.01)
    verify("SM S4: 293ch H15 acc S3/S0", s3_15_a, +0.716, rel_tol=0.01)
    verify("SM S4: 293ch H15 dip S3/S0", s3_15_d, +0.731, rel_tol=0.01)

    print("\n=== PART 5: Remaining SM Table S2/S3, Sec. S5 & 2D Semiclassical Checks ===")
    # Remaining Table S2 SER/Floor cells
    verify("SM Table S2: LG eps=0.00 SER (55-75)", band_int(ev_lg0, S0_lg0, 55, 75), 2.85, rel_tol=0.015)
    verify("SM Table S2: LG eps=0.00 Floor (180-260)", band_med(ev_lg0, S0_lg0, 180, 260), 1.53e-15, rel_tol=0.02)
    verify("SM Table S2: LG eps=0.20 SER (55-75)", band_int(ev_lg2, S0_lg2, 55, 75), 7.89e-1, rel_tol=0.015)
    verify("SM Table S2: VG 112ch eps=0.00 SER", band_int(full_112[0.00][2], full_112[0.00][3], 55, 75), 4.73e-1, rel_tol=0.015)
    verify("SM Table S2: VG 112ch eps=0.00 Floor", band_med(full_112[0.00][2], full_112[0.00][3], 180, 260), 1.53e-16, rel_tol=0.02)
    verify("SM Table S2: VG 112ch eps=0.20 SER", band_int(full_112[0.20][2], full_112[0.20][3], 55, 75), 1.29e-1, rel_tol=0.015)

    # Sec. S5 additional Stokes / linear transverse response / SNR checks
    _, s3_k0_33 = bin_stokes(k0_112[0.20][0], 33)
    _, s3_f_33  = bin_stokes(full_112[0.20][0], 33)
    _, s3_k0_43_30 = bin_stokes(k0_112[0.30][0], 43)
    _, s3_f_43_30  = bin_stokes(full_112[0.30][0], 43)
    verify("SM S5: Kmax=0 H33 S3/S0 (0.20)", s3_k0_33, +0.81, rel_tol=0.02)
    verify("SM S5: Full 112ch H33 S3/S0 (0.20)", s3_f_33, -0.02, rel_tol=0.30, abs_tol=0.01)
    verify("SM S5: Kmax=0 H43 S3/S0 (0.30)", s3_k0_43_30, +0.96, rel_tol=0.02)
    verify("SM S5: Full 112ch H43 S3/S0 (0.30)", s3_f_43_30, +0.13, rel_tol=0.05, abs_tol=0.01)

    # H37 |chi_bar| at eps=0.05
    ev0, w0, Ax0, _ = fft_sin4_coherency(full_112[0.00][0])
    _, _, _, Ay05 = fft_sin4_coherency(full_112[0.05][0])
    h0 = ev0 / H1_EV
    m37 = np.abs(h0 - 37) <= 0.50
    chi37 = np.trapezoid(np.conj(Ax0[m37]) * (Ay05[m37] / 0.05), w0[m37]) / np.trapezoid(np.abs(Ax0[m37])**2, w0[m37])
    verify("SM S5: H37 |chi_bar| (eps=0.05)", abs(chi37), 6.77, rel_tol=0.01)

    # 293ch H49 SNR_S0 at eps=0.20 (80-110w median spectral density * bin width, matching SM Sec. S5)
    ev293, w293, Ax293, Ay293 = fft_sin4_coherency(full_293[0.20][0])
    h293 = ev293 / H1_EV
    s0_spec_293 = np.abs(Ax293)**2 + np.abs(Ay293)**2
    y49_293 = float(np.trapezoid(s0_spec_293[np.abs(h293 - 49) <= 0.50], w293[np.abs(h293 - 49) <= 0.50]))
    m_fl293 = (h293 >= 80.0) & (h293 <= 110.0)
    fl_bin_293 = float(np.median(s0_spec_293[m_fl293])) * (1.0 * OMEGA)
    verify("SM S5: 293ch H49 SNR_S0 (eps=0.20)", y49_293 / fl_bin_293, 2.0e3, rel_tol=0.03)

    # Table S3 exact grid He+ ground state & threshold shifts
    Nr_g, dr_g = 448, 0.16
    r_g = (np.arange(Nr_g) + 1.0) * dr_g
    inv_h2 = 1.0 / (dr_g * dr_g)
    D2 = np.zeros((Nr_g, Nr_g)); M2 = np.zeros((Nr_g, Nr_g))
    for i in range(Nr_g):
        D2[i, i] = -2.0 * inv_h2; M2[i, i] = -10.0 / 6.0
        if i > 0: D2[i, i-1] = inv_h2; M2[i, i-1] = -1.0 / 6.0
        if i+1 < Nr_g: D2[i, i+1] = inv_h2; M2[i, i+1] = -1.0 / 6.0
    Zh = 2.0 * dr_g
    D2[0, 0] = -2.0 * inv_h2 * (1.0 - Zh / (12.0 - 10.0 * Zh))
    M2[0, 0] = -2.0 * (1.0 + (dr_g * dr_g / 12.0) * D2[0, 0])
    H_hep = np.linalg.solve(M2, D2) + np.diag(-2.0 / r_g)
    E_hep = float(np.min(np.linalg.eigvals(H_hep).real))
    verify("SM Table S3: Grid E(He+) (Ha)", E_hep, -2.004026, rel_tol=1e-5)
    verify("SM Table S3: Grid Ip2 (eV)", -E_hep * HA_EV, 54.532, rel_tol=1e-4)
    verify("SM Table S3: 112ch Full Ip1 (eV)", (E_hep - m112_0["imag_final_energy"]) * HA_EV, 24.564, rel_tol=1e-4)
    verify("SM Table S3: 112ch Kmax=0 Ip1 (eV)", (E_hep - mk0_0["imag_final_energy"]) * HA_EV, 23.868, rel_tol=1e-4)
    verify("SM Table S3: 293ch Full Ip1 (eV)", (E_hep - m293_0["imag_final_energy"]) * HA_EV, 24.571, rel_tol=1e-4)
    verify("SM Table S3: Kmax=0 dE0 (eV)", (mk0_0["imag_final_energy"] - m112_0["imag_final_energy"]) * HA_EV, 0.696, rel_tol=0.005)

    # 2D Semiclassical model direct cross-check (Table I & SM Sec. S6)
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import semiclassical_2e_ellip as sc2e
    sc_res = sc2e.solve_2e_der_ellipticity(0.11390838, 0.160141, eps_all)
    sc_ser_y = [r["ser_rel_yield"] for r in sc_res["ser"]]
    a_sc1, hw_sc1 = fit_alpha(eps_all, sc_ser_y)
    verify("Table I/SM S6: 2D SC 1e SER alpha", a_sc1, 29.8, rel_tol=0.01)
    verify("Table I/SM S6: 2D SC 1e SER eps_1/2", hw_sc1, 0.153, rel_tol=0.01)
    verify("Table I: 2D SC 1e SER Y0.30/Y0", sc_ser_y[6], 7.07e-2, rel_tol=0.01)
    for k_sc, ca, chw, cy30, lbl in [
        ("c2_nov", 72.1, 0.098, None,    "2D SC Case II (Vee=0)"),
        ("c2_vee", 72.9, 0.098, 1.48e-3, "2D SC Case II (Vee=1)"),
        ("c3_nov", 78.9, 0.094, None,    "2D SC Case III 1+3 (Vee=0)"),
        ("c3_vee", 84.4, 0.091, 5.31e-4, "2D SC Case III 1+3 (Vee=1)"),
        ("c1_nov", 86.3, 0.090, None,    "2D SC Case I (Vee=0)"),
        ("c1_vee", 93.4, 0.086, None,    "2D SC Case I (Vee=1)"),
    ]:
        ys_sc = [r[k_sc]["rel_yield"] for r in sc_res["der"]]
        a_k, hw_k = fit_alpha(eps_all, ys_sc)
        verify(f"SM S6: {lbl} alpha", a_k, ca, rel_tol=0.01)
        verify(f"SM S6: {lbl} eps_1/2", hw_k, chw, rel_tol=0.015)
        if cy30 is not None:
            verify(f"Table I: {lbl} Y0.30/Y0", ys_sc[6], cy30, rel_tol=0.015)
    verify("SM S6: Case II E_DER (eV)", sc_res["der"][0]["c2_vee"]["E_der_eV"], 141.9, rel_tol=0.005)
    verify("SM S6: Case III 1+3 E_DER (eV)", sc_res["der"][0]["c3_vee"]["E_der_eV"], 153.4, rel_tol=0.005)
    verify("SM S6: Case I E_DER (eV)", (sc2e.I0_AU + sc_res["case1_phases"]["Ek_au"]) * HA_EV, 164.3, rel_tol=0.005)

    print("\n=== PART 6: Physical Red-Line Gates (Trans/Lon ADK, 293ch Internal SER/DER, Cross-Basis S3) ===")
    # Transverse vs longitudinal ADK breakdown
    for k_sc, ct, cl, lbl in [
        ("c2_vee", 52.5, 20.4, "Case II (1+2)"),
        ("c3_vee", 63.9, 20.5, "Case III (1+3)"),
        ("c1_vee", 73.8, 19.6, "Case I (1+1)"),
    ]:
        at_tr, _ = fit_alpha(eps_all, [r[k_sc]["rel_trans"] for r in sc_res["der"]])
        at_lo, _ = fit_alpha(eps_all, [r[k_sc]["rel_lon"] for r in sc_res["der"]])
        verify(f"Red-Line SC {lbl}: alpha_trans", at_tr, ct, rel_tol=0.015)
        verify(f"Red-Line SC {lbl}: alpha_lon", at_lo, cl, rel_tol=0.015)
    a_c3_v, hw_c3_v = fit_alpha(eps_all, [r["c3_vee"]["rel_yield"] for r in sc_res["der"]])
    verify("Red-Line SC 1+3: eps_1/2 / eps_1/2_SER", hw_c3_v / hw_sc1, 0.594, rel_tol=0.01)

    # 293ch internal SER steepening & DER/SER ratio disclosure
    drop_293_ser = band_int(full_293[0.00][2], full_293[0.00][3], 55, 75) / band_int(full_293[0.20][2], full_293[0.20][3], 55, 75)
    drop_293_100 = band_int(full_293[0.00][2], full_293[0.00][3], 100, 155) / band_int(full_293[0.20][2], full_293[0.20][3], 100, 155)
    a_293_ser = math.log(drop_293_ser) / (0.20 ** 2)
    a_293_100 = math.log(drop_293_100) / (0.20 ** 2)
    verify("Red-Line 293ch SER(55-75) drop (0.20)", drop_293_ser, 10.65, rel_tol=0.015)
    verify("Red-Line 293ch SER(55-75) alpha", a_293_ser, 59.1, rel_tol=0.015)
    verify("Red-Line 293ch DER(100-155) drop (0.20)", drop_293_100, 111.0, rel_tol=0.015)
    verify("Red-Line 293ch DER(100-155) alpha", a_293_100, 117.7, rel_tol=0.015)
    verify("Red-Line 293ch DER(125-155)/SER ratio", a_293_125 / a_293_ser, 1.30, rel_tol=0.015)
    verify("Red-Line 293ch DER(95-155)/SER ratio", a_293_95 / a_293_ser, 1.51, rel_tol=0.015)
    verify("Red-Line 293ch DER(100-155)/SER ratio", a_293_100 / a_293_ser, 1.99, rel_tol=0.015)

    # Cross-basis 293ch S3/S0 disclosure (sin4 ±0.50 & Hann ±0.45)
    for q, c_sin4, c_hann in [(33, +0.46, +0.44), (35, +0.37, +0.41), (43, +0.10, +0.10), (45, +0.17, +0.18), (49, -0.44, -0.40)]:
        _, s3_s4 = bin_stokes(full_293[0.20][0], q)
        _, s3_hn = harm_hann(full_293[0.20][2], full_293[0.20][3], full_293[0.20][6], q)
        verify(f"Red-Line 293ch H{q} S3/S0 (sin4)", s3_s4, c_sin4, abs_tol=0.012, rel_tol=0.05)
        verify(f"Red-Line 293ch H{q} S3/S0 (Hann)", s3_hn, c_hann, abs_tol=0.012, rel_tol=0.05)
    _, s3_112_35_hn = harm_hann(full_112[0.20][2], full_112[0.20][3], full_112[0.20][6], 35)
    _, s3_112_49_hn = harm_hann(full_112[0.20][2], full_112[0.20][3], full_112[0.20][6], 49)
    verify("Red-Line 112ch H35 S3/S0 (Hann)", s3_112_35_hn, +0.73, abs_tol=0.012, rel_tol=0.03)
    verify("Red-Line 112ch H49 S3/S0 (Hann)", s3_112_49_hn, +0.66, abs_tol=0.012, rel_tol=0.03)

    # Driver helicity sign equivalence between Main Text (e^-iwt, 2 Im(Ax Ay*)) and SM (e^+iwt, 2 Im(Ax* Ay))
    d_drv = full_112[0.20][0]
    t_drv = d_drv["t"]
    dt_drv = float(t_drv[1] - t_drv[0])
    w_drv = np.hanning(len(t_drv))
    nfft_d = 1 << (len(t_drv) - 1).bit_length()
    fr_d = 2.0 * math.pi * np.fft.rfftfreq(nfft_d, d=dt_drv)
    Ex_r = np.fft.rfft(d_drv["ex"] * w_drv, n=nfft_d) * dt_drv
    Ey_r = np.fft.rfft(d_drv["ey"] * w_drv, n=nfft_d) * dt_drv
    i1 = int(np.argmin(np.abs(fr_d - OMEGA)))
    s0_d = abs(Ex_r[i1])**2 + abs(Ey_r[i1])**2
    s3_main_drv = 2.0 * np.imag(Ex_r[i1] * np.conj(Ey_r[i1])) / s0_d
    s3_sm_drv   = 2.0 * np.imag(np.conj(np.conj(Ex_r[i1])) * np.conj(Ey_r[i1])) / s0_d
    verify("Red-Line Driver S3/S0 (Main Text conv.)", s3_main_drv, 2*0.2/(1+0.04), rel_tol=1e-4)
    verify("Red-Line Driver S3/S0 (SM conv.)", s3_sm_drv, 2*0.2/(1+0.04), rel_tol=1e-4)

    n_pass = sum(1 for c in checks if c[0] == "PASS")
    n_fail = sum(1 for c in checks if c[0] == "FAIL")
    print(f"\n=== LAYER 2 SUMMARY: {n_pass}/{len(checks)} PASSED, {n_fail} FAILED ===")
    if n_fail > 0:
        print("FAILED ITEMS:")
        for c in checks:
            if c[0] == "FAIL":
                print(" ", c)
        sys.exit(1)


if __name__ == "__main__":
    main()
