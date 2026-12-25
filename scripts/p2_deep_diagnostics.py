#!/usr/bin/env python3
"""
P2 Deep Diagnostics & Referee-Proofing Engine (he2e-ii-elliptical-der)
======================================================================
Comprehensive, strictly OOM-guarded quantitative diagnostics for Paper II:
  1. Harmonic-by-harmonic audit of existing 112ch (Full, Kmax=0, Vee=0), 293ch (Full),
     and 3D SAE CSVs: H15-H29 & H31-H49 integrated vs peak yields, odd-to-even
     interference contrast, Hann vs sin^4 window, Ehrenfest acceleration vs dipole
     length, fractional band-integral weights, and internal DER/SER ratios.
  2. OOM-safe 3D SAE qprop1e elliptical l_max convergence ladder at exact matched
     He 400 nm, I=0.90e15 W/cm^2, 8-cycle sin^2 pulse, Nr=448, dr=0.16 across
     l_max = 3, 4, 5, 6, 8, 12, 16, 24, 31 (eps=0.00 & 0.20), plus dt=0.005 check
     and full 11-point eps scan at converged l_max.
  3. Band-integrated Stokes polarization invariants (<|S3|>/<S0>, net sum(S3)/sum(S0),
     degree of polarization P, polarization-ellipse tilt psi, and unweighted harmonic
     medians/means) across DER (100-155, 125-155, 95-155 eV) and SER (55-75 eV)
     comparing 112ch Full, 112ch Kmax=0, 293ch Full, and 3D SAE l_max ladder.
  4. Exact time-origin-invariant quantum complex-time elliptical 1e-SFA & 2e-SFA
     cross-check (with exact analytical envelope-theorem transverse/longitudinal
     budget decomposition) PLUS full parameter-sensitivity sweep of the 2D
     semiclassical model (soft_a, tunnel exit r_ex, n_steps, impact radius).

STRICT OOM GUARDRAILS:
  - Auto-detects /tmp/he2e_sim.lock via /proc/self/fd; acquires exclusive flock (1800s)
    around every heavy C++ simulation when not already held.
  - Verifies /proc/meminfo MemAvailable >= 3,670,016 kB (3.50 GiB) before EVERY run.
  - Enforces prlimit --as=1610612736 (1.50 GiB), OMP_NUM_THREADS=6, OPENBLAS_NUM_THREADS=1,
    MKL_NUM_THREADS=1, MALLOC_ARENA_MAX=2; logs peak ru_maxrss & MemAvailable before/after.
"""
from __future__ import annotations

import argparse
import csv
import fcntl
import json
import math
import os
import resource
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

DEFAULT_DATA_ROOT = "/home/marcelo-group/Desktop/he2e-iii-entanglement/results/lineshine_real"
DEFAULT_SAE_10CYC_DIR = "/home/marcelo-group/Desktop/he2e-i-linear-der/results/lineshine_real/ellip_1e"
QPROP1E_BIN = str(REPO_ROOT / "bin" / "qprop1e")
LOCK_PATH = "/tmp/he2e_sim.lock"
MIN_MEM_AVAIL_KB = 3670016      # 3.50 GiB floor
PRLIMIT_AS_BYTES = 1610612736   # 1.50 GiB virtual address space cap

HA_EV = 27.211386245988
I_AU_WCM2 = 3.5094452e16
OMEGA_400 = 0.1139083788875
E0_I090 = 0.160141
H1_EV = OMEGA_400 * HA_EV
UP_I090_AU = (E0_I090 ** 2) / (4.0 * OMEGA_400 ** 2)
UP_I090_EV = UP_I090_AU * HA_EV

IP1_NIST_EV = 24.5874
IP2_NIST_EV = 54.4178
IP1_SC_AU = 0.90357
IP2_SC_AU = 2.00000

# Classical CW return seeds (alpha_1, alpha_2, alpha_r) matching he2e-iv-der-caustics
_CLASSICAL_2E_SEEDS = {
    "1+1": (0.313407547454, 0.313407547454, 4.398981432931),
    "1+2": (-3.03899596, 0.28559417, 4.48646496),
    "1+3": (-6.17052708, 0.28000516, 4.50447119),
}
_CLASSICAL_1E_SEED = (0.313407547454, 4.398981432931)


# =============================================================================
# 0. Strict Multi-Repo Lock & OOM Telemetry Utilities
# =============================================================================
def read_mem_available_kb() -> int:
    with open("/proc/meminfo", "r", encoding="utf-8") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1])
    return -1


def read_self_vmhwm_mib() -> float:
    """Read exact process-specific peak RSS (VmHWM) from /proc/self/status."""
    with open("/proc/self/status", "r", encoding="utf-8") as f:
        for line in f:
            if line.startswith("VmHWM:"):
                return float(line.split()[1]) / 1024.0
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0


def is_lock_already_held(lock_path: str = LOCK_PATH) -> bool:
    """Auto-detect if lock_path is already open/held by an ancestor flock via /proc/self/fd."""
    try:
        target_st = os.stat(lock_path)
    except FileNotFoundError:
        return False
    fd_dir = "/proc/self/fd"
    if not os.path.isdir(fd_dir):
        return False
    for name in os.listdir(fd_dir):
        try:
            fd_num = int(name)
            st = os.fstat(fd_num)
            if st.st_dev == target_st.st_dev and st.st_ino == target_st.st_ino:
                return True
        except OSError:
            continue
    return False


@contextmanager
def exclusive_sim_lock(lock_path: str = LOCK_PATH, timeout_s: float = 1800.0):
    """Acquire exclusive multi-repo flock unless already held by parent process."""
    if is_lock_already_held(lock_path):
        yield {"already_held": True, "wait_s": 0.0}
        return
    fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o666)
    t0 = time.monotonic()
    try:
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() - t0 > timeout_s:
                    raise TimeoutError(f"Timed out waiting {timeout_s}s for {lock_path}")
                time.sleep(0.5)
        yield {"already_held": False, "wait_s": round(time.monotonic() - t0, 3)}
    finally:
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


def run_oom_safe_qprop1e(
    l_max: int,
    eps: float,
    out_dir: str,
    dt: float = 0.010,
    cycles: float = 8.0,
    Nr: int = 448,
    dr: float = 0.16,
    force_rerun: bool = False,
) -> Dict[str, Any]:
    """
    Run local bin/qprop1e under strict OOM guardrails (flock, MemAvailable >= 3.5 GiB,
    prlimit --as=1.5 GiB, OMP_NUM_THREADS=6, exact wait4 child ru_maxrss tracking).
    """
    os.makedirs(out_dir, exist_ok=True)
    L_val = int(l_max) + 1  # qprop1e runs l = 0 .. L-1
    eps_tag = f"{int(round(eps * 100)):03d}"
    dt_tag = f"_dt{int(round(dt * 1000)):03d}" if abs(dt - 0.010) > 1e-9 else ""
    base = f"sae_8cyc_lmax{l_max:02d}_eps{eps_tag}{dt_tag}"
    csv_path = os.path.join(out_dir, base + ".csv")
    json_path = os.path.join(out_dir, base + ".json")

    if (not force_rerun) and os.path.isfile(csv_path) and os.path.isfile(json_path) and os.path.getsize(csv_path) > 1000:
        with open(json_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        meta["cached"] = True
        meta["csv_path"] = csv_path
        meta["json_path"] = json_path
        return meta

    sample_every = max(1, int(round(0.040 / dt)))  # 0.04 a.u. output cadence matching 6D CSVs
    cmd = [
        "prlimit", f"--as={PRLIMIT_AS_BYTES}",
        QPROP1E_BIN,
        "--dim", "44",
        "--backend", "parity_split",
        "--even-z-parity",
        "--he-sae",
        "--Nr", str(Nr),
        "--dr", f"{dr:.6f}",
        "--L", str(L_val),
        "--imag-width", "28.0",
        "--imag-vmax", "6.0",
        "--imag-order", "4",
        "--pulse", "sin2_ellip",
        "--omega", f"{OMEGA_400:.10f}",
        "--E0", f"{E0_I090:.6f}",
        "--ellipticity", f"{eps:.4f}",
        "--cycles", f"{cycles:.2f}",
        "--dt", f"{dt:.6f}",
        "--imag-steps", "800",
        "--imag-dt", "0.010",
        "--sample-every", str(sample_every),
        "--threads", "6",
        "--trace-csv", csv_path,
    ]
    env = os.environ.copy()
    env.update({
        "OMP_NUM_THREADS": "6",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
        "MALLOC_ARENA_MAX": "2",
    })

    with exclusive_sim_lock() as lock_info:
        mem_before = read_mem_available_kb()
        if mem_before < MIN_MEM_AVAIL_KB:
            raise MemoryError(
                f"OOM guardrail abort before qprop1e lmax={l_max} eps={eps}: "
                f"MemAvailable={mem_before} kB < {MIN_MEM_AVAIL_KB} kB"
            )
        t0 = time.monotonic()
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env, text=True)
        _, status, rusage = os.wait4(proc.pid, 0)
        wall_s = time.monotonic() - t0
        stdout = proc.stdout.read() if proc.stdout else ""
        stderr = proc.stderr.read() if proc.stderr else ""
        if proc.stdout:
            proc.stdout.close()
        if proc.stderr:
            proc.stderr.close()
        exit_code = os.waitstatus_to_exitcode(status)
        mem_after = read_mem_available_kb()
        child_rss_mib = float(rusage.ru_maxrss) / 1024.0
        if exit_code != 0:
            raise RuntimeError(
                f"qprop1e failed (rc={exit_code}) at lmax={l_max}, eps={eps}: {stderr[:500]}"
            )
        meta = json.loads(stdout)
        meta.update({
            "l_max": int(l_max),
            "dt_sample": sample_every * dt,
            "wall_s": round(wall_s, 3),
            "child_peak_rss_mib": round(child_rss_mib, 3),
            "mem_available_before_kb": mem_before,
            "mem_available_after_kb": mem_after,
            "lock_wait_s": lock_info["wait_s"],
            "cached": False,
            "csv_path": csv_path,
            "json_path": json_path,
        })
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)
        print(f"  [qprop1e] l_max={l_max:2d} (L={L_val:2d}, ch={meta['n_chan']:3d}) eps={eps:.2f} dt={dt:.3f} "
              f"wall={wall_s:.1f}s rss={child_rss_mib:.2f}MiB mem={mem_after//1024}MiB", flush=True)
        return meta


# =============================================================================
# 1. Spectral, Harmonic, and Band-Integrated Stokes Analysis Helpers
# =============================================================================
def load_csv(path: str) -> Dict[str, np.ndarray]:
    with open(path, "r", encoding="utf-8") as f:
        r = csv.DictReader(f)
        cols = {k: [] for k in r.fieldnames}
        for row in r:
            for k, v in row.items():
                cols[k].append(float(v))
    return {k: np.array(v, dtype=float) for k, v in cols.items()}


def compute_spectrum(
    d: Dict[str, np.ndarray],
    window: str = "hann",
    use_dipole: bool = False,
) -> Dict[str, np.ndarray]:
    """
    Compute complex harmonic fields (Ax, Ay) and Stokes spectral densities (S0, S1, S2, S3)
    in the unified convention where driver helicity at eps > 0 is +2*eps/(1+eps^2):
      - Main Text (e^{-i Omega t}): Ax = rfft(w * acc_x), S3 = 2 Im(Ax Ay*)
      - Identical in sign to SM (e^{+i Omega t}): S3 = 2 Im(Ax_SM* Ay_SM)
    """
    t = d["t"]
    dt = float(t[1] - t[0])
    n = len(t)
    if window == "hann":
        w = np.hanning(n)
        nfft = 1 << (n - 1).bit_length()
    elif window == "sin4":
        w = np.sin(math.pi * np.linspace(0.0, 1.0, n)) ** 4
        nfft = 1 << int(math.ceil(math.log2(n * 4)))
    else:
        raise ValueError(f"Unknown window={window!r}")

    freqs_au = 2.0 * math.pi * np.fft.rfftfreq(nfft, d=dt)
    ev = freqs_au * HA_EV
    h = ev / H1_EV

    if use_dipole:
        sx = (d["dip_x"] - np.mean(d["dip_x"])) * w
        sy = (d["dip_y"] - np.mean(d["dip_y"])) * w
        Ax = np.fft.rfft(sx, n=nfft) * dt * (-(freqs_au ** 2))
        Ay = np.fft.rfft(sy, n=nfft) * dt * (-(freqs_au ** 2))
    else:
        sx = (d["acc_x"] - np.mean(d["acc_x"])) * w
        sy = (d["acc_y"] - np.mean(d["acc_y"])) * w
        Ax = np.fft.rfft(sx, n=nfft) * dt
        Ay = np.fft.rfft(sy, n=nfft) * dt

    S0 = np.abs(Ax) ** 2 + np.abs(Ay) ** 2
    S1 = np.abs(Ax) ** 2 - np.abs(Ay) ** 2
    S2 = 2.0 * np.real(Ax * np.conj(Ay))
    S3 = 2.0 * np.imag(Ax * np.conj(Ay))
    return {"ev": ev, "h": h, "freqs_au": freqs_au, "Ax": Ax, "Ay": Ay, "S0": S0, "S1": S1, "S2": S2, "S3": S3}


def harmonic_obs(spec: Dict[str, np.ndarray], q: int, half_w: float) -> Dict[str, float]:
    h = spec["h"]
    m = np.abs(h - q) <= half_w
    s0 = float(np.trapezoid(spec["S0"][m], h[m]))
    s1 = float(np.trapezoid(spec["S1"][m], h[m]))
    s2 = float(np.trapezoid(spec["S2"][m], h[m]))
    s3 = float(np.trapezoid(spec["S3"][m], h[m]))
    s0_ev = float(np.trapezoid(spec["S0"][m], spec["ev"][m]))

    m_pk = np.abs(h - q) <= 0.25
    pk_s0 = float(np.max(spec["S0"][m_pk])) if np.any(m_pk) else 0.0

    # Odd-to-even contrast to detect destructive interference dips cleanly
    m_lo = np.abs(h - (q - 1)) <= half_w
    m_hi = np.abs(h - (q + 1)) <= half_w
    y_even = 0.5 * (float(np.trapezoid(spec["S0"][m_lo], h[m_lo])) + float(np.trapezoid(spec["S0"][m_hi], h[m_hi])))
    contrast = s0 / max(y_even, 1e-300)

    s1n = s1 / max(s0, 1e-300)
    s2n = s2 / max(s0, 1e-300)
    s3n = max(-1.0, min(1.0, s3 / max(s0, 1e-300)))
    P_q = math.sqrt(min(1.0, s1n * s1n + s2n * s2n + s3n * s3n))
    psi_deg = 0.5 * math.degrees(math.atan2(s2n, s1n))
    return {
        "q": int(q),
        "energy_eV": float(q * H1_EV),
        "yield": s0,
        "yield_eV_int": s0_ev,
        "peak_S0": pk_s0,
        "odd_to_even_contrast": contrast,
        "S1_over_S0": s1n,
        "S2_over_S0": s2n,
        "S3_over_S0": s3n,
        "abs_S3_over_S0": abs(s3n),
        "P_q": P_q,
        "psi_deg": psi_deg,
    }


def band_stokes_invariants(
    spec: Dict[str, np.ndarray],
    e_min: float,
    e_max: float,
    odd_qs: Sequence[int],
    half_w: float,
) -> Dict[str, Any]:
    """
    Compute BOTH continuous band-integrated and discrete odd-harmonic Stokes invariants:
      - <|S3|>/<S0> = int |S3(E)| dE / int S0(E) dE
      - net S3 / S0 = int S3(E) dE / int S0(E) dE  and  |int S3| / int S0
      - band polarization-ellipse tilt psi_band = 0.5 * atan2(int S2, int S1)
      - power-weighted mean unsigned tilt <|psi|>
      - discrete odd-harmonic power-weighted AND unweighted mean/median circularity & tilt
    """
    ev = spec["ev"]
    m = (ev >= e_min) & (ev <= e_max)
    S0, S1, S2, S3 = spec["S0"][m], spec["S1"][m], spec["S2"][m], spec["S3"][m]
    ev_m = ev[m]

    iS0 = float(np.trapezoid(S0, ev_m))
    iS1 = float(np.trapezoid(S1, ev_m))
    iS2 = float(np.trapezoid(S2, ev_m))
    iS3 = float(np.trapezoid(S3, ev_m))
    iAbsS3 = float(np.trapezoid(np.abs(S3), ev_m))
    psi_arr = 0.5 * np.degrees(np.arctan2(S2, S1))
    mean_abs_psi = float(np.trapezoid(S0 * np.abs(psi_arr), ev_m) / max(iS0, 1e-300))

    net_s3 = iS3 / max(iS0, 1e-300)
    avg_abs_s3 = iAbsS3 / max(iS0, 1e-300)
    P_band = math.sqrt(iS1 * iS1 + iS2 * iS2 + iS3 * iS3) / max(iS0, 1e-300)
    psi_band_deg = 0.5 * math.degrees(math.atan2(iS2, iS1))
    chi_band_deg = 0.5 * math.degrees(math.asin(max(-1.0, min(1.0, net_s3))))

    # Discrete odd-harmonic bin invariants
    hobs = [harmonic_obs(spec, q, half_w) for q in odd_qs]
    sum_s0 = sum(x["yield"] for x in hobs)
    sum_s1 = sum(x["yield"] * x["S1_over_S0"] for x in hobs)
    sum_s2 = sum(x["yield"] * x["S2_over_S0"] for x in hobs)
    sum_s3 = sum(x["yield"] * x["S3_over_S0"] for x in hobs)
    sum_abs_s3 = sum(x["yield"] * x["abs_S3_over_S0"] for x in hobs)
    abs_s3_list = [x["abs_S3_over_S0"] for x in hobs]
    s3_list = [x["S3_over_S0"] for x in hobs]
    abs_psi_list = [abs(x["psi_deg"]) for x in hobs]

    return {
        "band_eV": [float(e_min), float(e_max)],
        "odd_harmonics": [int(q) for q in odd_qs],
        "continuous": {
            "S0_int": iS0,
            "S0_median": float(np.median(S0)),
            "avg_abs_S3_over_S0": avg_abs_s3,
            "net_S3_over_S0": net_s3,
            "abs_net_S3_over_S0": abs(net_s3),
            "S1_over_S0": iS1 / max(iS0, 1e-300),
            "S2_over_S0": iS2 / max(iS0, 1e-300),
            "P_band": P_band,
            "psi_band_deg": psi_band_deg,
            "chi_band_deg": chi_band_deg,
            "power_weighted_abs_psi_deg": mean_abs_psi,
        },
        "odd_harmonic_bins": {
            "power_weighted_avg_abs_S3_over_S0": sum_abs_s3 / max(sum_s0, 1e-300),
            "power_weighted_net_S3_over_S0": sum_s3 / max(sum_s0, 1e-300),
            "power_weighted_abs_net_S3_over_S0": abs(sum_s3) / max(sum_s0, 1e-300),
            "power_weighted_psi_deg": 0.5 * math.degrees(math.atan2(sum_s2, sum_s1)),
            "unweighted_mean_abs_S3_over_S0": float(np.mean(abs_s3_list)),
            "unweighted_median_abs_S3_over_S0": float(np.median(abs_s3_list)),
            "unweighted_mean_S3_over_S0": float(np.mean(s3_list)),
            "unweighted_median_S3_over_S0": float(np.median(s3_list)),
            "unweighted_mean_abs_psi_deg": float(np.mean(abs_psi_list)),
            "per_harmonic_S3_over_S0": {f"H{x['q']}": round(x["S3_over_S0"], 4) for x in hobs},
            "per_harmonic_psi_deg": {f"H{x['q']}": round(x["psi_deg"], 2) for x in hobs},
        },
    }


def fit_alpha_multipoint(eps_list: Sequence[float], y_list: Sequence[float], max_eps: float = 0.305) -> Tuple[float, float]:
    e = np.asarray(eps_list, dtype=float)
    y = np.asarray(y_list, dtype=float) / max(float(y_list[0]), 1e-300)
    m = (e > 0.0) & (e <= max_eps) & (y > 0.0)
    e2 = e[m] ** 2
    alpha = float(-np.sum(e2 * np.log(y[m])) / max(np.sum(e2 ** 2), 1e-30))
    return alpha, math.sqrt(math.log(2.0) / max(alpha, 1e-12))


# =============================================================================
# 2. Pillar A: Deep Harmonic-by-Harmonic Audit of 112ch vs 293ch vs 3D SAE
# =============================================================================
def run_pillar_a_existing_csv_audit(data_root: str, sae_10cyc_dir: str) -> Dict[str, Any]:
    dir_112 = os.path.join(data_root, "6d_ellip_vel_112ch_I090")
    dir_293 = os.path.join(data_root, "6d_ellip_vel_293ch_I090")

    eps_all = [0.00, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50]
    raw_112 = {e: load_csv(os.path.join(dir_112, f"he6d_vel_112ch_I090_full_eps{int(round(e*100)):03d}.csv")) for e in eps_all}
    raw_k0 = {e: load_csv(os.path.join(dir_112, f"he6d_vel_112ch_I090_kmax0_eps{int(round(e*100)):03d}.csv")) for e in (0.00, 0.20, 0.30)}
    raw_293 = {e: load_csv(os.path.join(dir_293, f"he6d_vel_293ch_I090_full_eps{int(round(e*100)):03d}.csv")) for e in (0.00, 0.20)}
    raw_sae10 = {e: load_csv(os.path.join(sae_10cyc_dir, f"he400_eps{int(round(e*100)):03d}.csv")) for e in (0.00, 0.20, 0.30)}

    odd_qs = [15, 17, 19, 21, 23, 25, 27, 29, 31, 33, 35, 37, 39, 41, 43, 45, 47, 49]
    ser_qs = [15, 17, 19, 21, 23, 25]
    ser_in_55_75 = [19, 21, 23]
    der_qs = [33, 35, 37, 39, 41, 43, 45, 47, 49]
    der_hi_qs = [41, 43, 45, 47, 49]

    out_windows = {}
    for win, hw in (("hann", 0.45), ("sin4", 0.50)):
        sp112 = {e: compute_spectrum(raw_112[e], win, False) for e in eps_all}
        sp112_dip = {e: compute_spectrum(raw_112[e], win, True) for e in (0.00, 0.20)}
        sp293 = {e: compute_spectrum(raw_293[e], win, False) for e in (0.00, 0.20)}
        sp293_dip = {e: compute_spectrum(raw_293[e], win, True) for e in (0.00, 0.20)}
        spk0 = {e: compute_spectrum(raw_k0[e], win, False) for e in (0.00, 0.20, 0.30)}
        spsae = {e: compute_spectrum(raw_sae10[e], win, False) for e in (0.00, 0.20, 0.30)}

        def band_int(sp, e1, e2):
            m = (sp["ev"] >= e1) & (sp["ev"] <= e2)
            return float(np.trapezoid(sp["S0"][m], sp["ev"][m]))

        def band_med(sp, e1, e2):
            m = (sp["ev"] >= e1) & (sp["ev"] <= e2)
            return float(np.median(sp["S0"][m]))

        tot_ser_112_0 = band_int(sp112[0.00], 55.0, 75.0)
        tot_ser_293_0 = band_int(sp293[0.00], 55.0, 75.0)
        tot_der100_293_0 = band_int(sp293[0.00], 100.0, 155.0)
        tot_der125_293_0 = band_int(sp293[0.00], 125.0, 155.0)

        per_harm = {}
        for q in odd_qs:
            h112_0 = harmonic_obs(sp112[0.00], q, hw)
            h112_2 = harmonic_obs(sp112[0.20], q, hw)
            h112_d0 = harmonic_obs(sp112_dip[0.00], q, hw)
            h112_d2 = harmonic_obs(sp112_dip[0.20], q, hw)
            h293_0 = harmonic_obs(sp293[0.00], q, hw)
            h293_2 = harmonic_obs(sp293[0.20], q, hw)
            h293_d0 = harmonic_obs(sp293_dip[0.00], q, hw)
            h293_d2 = harmonic_obs(sp293_dip[0.20], q, hw)
            hk0_0 = harmonic_obs(spk0[0.00], q, hw)
            hk0_2 = harmonic_obs(spk0[0.20], q, hw)
            hsae_0 = harmonic_obs(spsae[0.00], q, hw)
            hsae_2 = harmonic_obs(spsae[0.20], q, hw)

            ys_112_all = [harmonic_obs(sp112[e], q, hw)["yield"] for e in eps_all]
            a112_mp, _ = fit_alpha_multipoint(eps_all, ys_112_all)

            def beta02(y0, y2):
                return float(-math.log(max(y2, 1e-300) / max(y0, 1e-300)) / 0.04)

            per_harm[f"H{q}"] = {
                "q": q,
                "energy_eV": round(q * H1_EV, 3),
                "beta02_112_acc": beta02(h112_0["yield"], h112_2["yield"]),
                "beta02_112_dip": beta02(h112_d0["yield"], h112_d2["yield"]),
                "beta02_112_peak": beta02(h112_0["peak_S0"], h112_2["peak_S0"]),
                "alpha_112_multipoint": a112_mp,
                "beta02_kmax0_acc": beta02(hk0_0["yield"], hk0_2["yield"]),
                "beta02_293_acc": beta02(h293_0["yield"], h293_2["yield"]),
                "beta02_293_dip": beta02(h293_d0["yield"], h293_d2["yield"]),
                "beta02_293_peak": beta02(h293_0["peak_S0"], h293_2["peak_S0"]),
                "beta02_sae10_acc": beta02(hsae_0["yield"], hsae_2["yield"]),
                "yield_ratio_293_over_112_eps0": h293_0["yield"] / max(h112_0["yield"], 1e-300),
                "yield_ratio_293_over_112_eps020": h293_2["yield"] / max(h112_2["yield"], 1e-300),
                "dip_over_acc_293_eps0": h293_d0["yield"] / max(h293_0["yield"], 1e-300),
                "dip_over_acc_293_eps020": h293_d2["yield"] / max(h293_2["yield"], 1e-300),
                "contrast_112_eps0": h112_0["odd_to_even_contrast"],
                "contrast_112_eps020": h112_2["odd_to_even_contrast"],
                "contrast_293_eps0": h293_0["odd_to_even_contrast"],
                "contrast_293_eps020": h293_2["odd_to_even_contrast"],
                "frac_of_55_75_band_112_eps0": (h112_0["yield_eV_int"] / tot_ser_112_0) if q in ser_in_55_75 else 0.0,
                "frac_of_55_75_band_293_eps0": (h293_0["yield_eV_int"] / tot_ser_293_0) if q in ser_in_55_75 else 0.0,
                "frac_of_100_155_band_293_eps0": (h293_0["yield_eV_int"] / tot_der100_293_0) if q in der_qs else 0.0,
                "frac_of_125_155_band_293_eps0": (h293_0["yield_eV_int"] / tot_der125_293_0) if q in der_hi_qs else 0.0,
                "S3_over_S0_112_eps020": h112_2["S3_over_S0"],
                "S3_over_S0_kmax0_eps020": hk0_2["S3_over_S0"],
                "S3_over_S0_293_eps020": h293_2["S3_over_S0"],
                "S3_over_S0_293_dip_eps020": h293_d2["S3_over_S0"],
                "S3_over_S0_sae10_eps020": hsae_2["S3_over_S0"],
                "psi_deg_112_eps020": h112_2["psi_deg"],
                "psi_deg_kmax0_eps020": hk0_2["psi_deg"],
                "psi_deg_293_eps020": h293_2["psi_deg"],
            }

        # Band & aggregate estimators at eps=0.20 (112ch vs 293ch vs SAE10)
        bands = {
            "SER_45_75": (45.0, 75.0),
            "SER_50_75": (50.0, 75.0),
            "SER_55_75": (55.0, 75.0),
            "DER_95_155": (95.0, 155.0),
            "DER_100_155": (100.0, 155.0),
            "DER_125_155": (125.0, 155.0),
            "DER_130_148": (130.0, 148.0),
        }
        band_summary = {}
        for bname, (e1, e2) in bands.items():
            row_b = {}
            for tag, sp_pair in (("112ch", sp112), ("293ch", sp293), ("kmax0", spk0), ("sae10", spsae)):
                bi0, bi2 = band_int(sp_pair[0.00], e1, e2), band_int(sp_pair[0.20], e1, e2)
                bm0, bm2 = band_med(sp_pair[0.00], e1, e2), band_med(sp_pair[0.20], e1, e2)
                row_b[tag] = {
                    "drop_int_020": bi0 / max(bi2, 1e-300),
                    "beta_int_020": math.log(bi0 / max(bi2, 1e-300)) / 0.04,
                    "drop_med_020": bm0 / max(bm2, 1e-300),
                    "beta_med_020": math.log(bm0 / max(bm2, 1e-300)) / 0.04,
                }
            band_summary[bname] = row_b

        # Harmonic-level robust aggregates for 293ch (diagnosing H19 & H35 interference dips!)
        b293_ser_all = [per_harm[f"H{q}"]["beta02_293_acc"] for q in (15, 17, 19, 21, 23)]
        b293_ser_no19 = [per_harm[f"H{q}"]["beta02_293_acc"] for q in (15, 17, 21, 23)]
        b293_ser_17_23 = [per_harm[f"H{q}"]["beta02_293_acc"] for q in (17, 19, 21, 23)]
        b293_der_all = [per_harm[f"H{q}"]["beta02_293_acc"] for q in der_qs]
        b293_der_no35 = [per_harm[f"H{q}"]["beta02_293_acc"] for q in der_qs if q != 35]
        b112_ser_17_23 = [per_harm[f"H{q}"]["beta02_112_acc"] for q in (17, 19, 21, 23)]
        b112_der_clean = [per_harm[f"H{q}"]["beta02_112_acc"] for q in (33, 35, 43, 45, 47)]

        # Also check 55-75 eV band integral EXCLUDING the H19 dip bin [57.4, 60.4 eV]
        m_no19 = (sp293[0.00]["ev"] >= 55.0) & (sp293[0.00]["ev"] <= 75.0) & (np.abs(sp293[0.00]["h"] - 19.0) > hw)
        bi293_no19_0 = float(np.trapezoid(sp293[0.00]["S0"][m_no19], sp293[0.00]["ev"][m_no19]))
        bi293_no19_2 = float(np.trapezoid(sp293[0.20]["S0"][m_no19], sp293[0.20]["ev"][m_no19]))
        beta_293_55_75_no19 = math.log(bi293_no19_0 / max(bi293_no19_2, 1e-300)) / 0.04

        agg_293 = {
            "ser_H15_23_median_beta": float(np.median(b293_ser_all)),
            "ser_H15_23_mean_beta": float(np.mean(b293_ser_all)),
            "ser_H15_23_excl_H19_mean_beta": float(np.mean(b293_ser_no19)),
            "ser_H17_23_median_beta": float(np.median(b293_ser_17_23)),
            "ser_55_75_band_int_beta": band_summary["SER_55_75"]["293ch"]["beta_int_020"],
            "ser_55_75_band_int_excl_H19_beta": beta_293_55_75_no19,
            "ser_55_75_band_med_beta": band_summary["SER_55_75"]["293ch"]["beta_med_020"],
            "ser_50_75_band_int_beta": band_summary["SER_50_75"]["293ch"]["beta_int_020"],
            "ser_50_75_112ch_band_int_beta": band_summary["SER_50_75"]["112ch"]["beta_int_020"],
            "ser_45_75_band_int_beta": band_summary["SER_45_75"]["293ch"]["beta_int_020"],
            "der_H33_49_median_beta": float(np.median(b293_der_all)),
            "der_H33_49_mean_beta": float(np.mean(b293_der_all)),
            "der_H33_49_excl_H35_mean_beta": float(np.mean(b293_der_no35)),
            "internal_ratio_der_med_over_ser_med": float(np.median(b293_der_all) / np.median(b293_ser_all)),
            "internal_ratio_der_no35_over_ser_no19": float(np.mean(b293_der_no35) / np.mean(b293_ser_no19)),
            "internal_ratio_der125_over_ser55_75_int": band_summary["DER_125_155"]["293ch"]["beta_int_020"] / band_summary["SER_55_75"]["293ch"]["beta_int_020"],
            "internal_ratio_der100_over_ser55_75_int": band_summary["DER_100_155"]["293ch"]["beta_int_020"] / band_summary["SER_55_75"]["293ch"]["beta_int_020"],
            "internal_ratio_der125_over_ser50_75_int": band_summary["DER_125_155"]["293ch"]["beta_int_020"] / band_summary["SER_50_75"]["293ch"]["beta_int_020"],
            "internal_ratio_der95_over_ser50_75_int": band_summary["DER_95_155"]["293ch"]["beta_int_020"] / band_summary["SER_50_75"]["293ch"]["beta_int_020"],
            "internal_ratio_der100_over_ser50_75_int": band_summary["DER_100_155"]["293ch"]["beta_int_020"] / band_summary["SER_50_75"]["293ch"]["beta_int_020"],
            "internal_ratio_der125_over_ser45_75_int": band_summary["DER_125_155"]["293ch"]["beta_int_020"] / band_summary["SER_45_75"]["293ch"]["beta_int_020"],
            "internal_ratio_der100_over_ser45_75_int": band_summary["DER_100_155"]["293ch"]["beta_int_020"] / band_summary["SER_45_75"]["293ch"]["beta_int_020"],
            "112ch_ser_H17_23_mean_beta02": float(np.mean(b112_ser_17_23)),
            "112ch_der_clean_mean_beta02": float(np.mean(b112_der_clean)),
        }

        # Exact SNR table relative to 80-110*omega median floor (for Fig. 4b SNR >= 10 mask)
        def compute_snr_map(sp_dict):
            snr_out = {}
            for e_val, sp in sp_dict.items():
                m_fl = (sp["h"] >= 80.0) & (sp["h"] <= 110.0)
                fl_bin = float(np.median(sp["S0"][m_fl])) * (2.0 * hw)
                snr_out[f"{e_val:.2f}"] = {
                    f"H{q}": round(harmonic_obs(sp, q, hw)["yield"] / max(fl_bin, 1e-300), 2)
                    for q in odd_qs
                }
            return snr_out

        snr_tables = {
            "112ch_full": compute_snr_map(sp112),
            "112ch_kmax0": compute_snr_map(spk0),
            "293ch_full": compute_snr_map(sp293),
        }

        # Pillar C: Band-integrated Stokes invariants across all datasets
        stokes_bands = {
            "DER_100_155": (100.0, 155.0, [33, 35, 37, 39, 41, 43, 45, 47, 49]),
            "DER_125_155": (125.0, 155.0, [41, 43, 45, 47, 49]),
            "DER_130_148": (130.0, 148.0, [43, 45, 47]),
            "DER_95_155": (95.0, 155.0, [31, 33, 35, 37, 39, 41, 43, 45, 47, 49]),
            "SER_50_75": (50.0, 75.0, [17, 19, 21, 23]),
            "SER_55_75": (55.0, 75.0, [19, 21, 23]),
            "SER_45_75": (45.0, 75.0, [15, 17, 19, 21, 23]),
        }
        stokes_out = {}
        for bname, (e1, e2, qs_b) in stokes_bands.items():
            stokes_out[bname] = {
                "112ch_full_eps020": band_stokes_invariants(sp112[0.20], e1, e2, qs_b, hw),
                "112ch_kmax0_eps020": band_stokes_invariants(spk0[0.20], e1, e2, qs_b, hw),
                "293ch_full_eps020": band_stokes_invariants(sp293[0.20], e1, e2, qs_b, hw),
                "112ch_full_eps030": band_stokes_invariants(sp112[0.30], e1, e2, qs_b, hw),
                "112ch_kmax0_eps030": band_stokes_invariants(spk0[0.30], e1, e2, qs_b, hw),
                "112ch_full_eps045": band_stokes_invariants(sp112[0.45], e1, e2, qs_b, hw),
                "112ch_full_eps_sweep": {
                    f"{e:.2f}": band_stokes_invariants(sp112[e], e1, e2, qs_b, hw)["continuous"]
                    for e in eps_all if e > 0.0
                },
            }

        # Mid-pulse peak vs post-pulse final exchange residual audit (Referee B B2)
        dir_lz = os.path.join(data_root, "6d_vel_verdict_linz")
        exch_audit = {}
        for tag, path_c in [
            ("112ch_full_eps000", os.path.join(dir_112, "he6d_vel_112ch_I090_full_eps000.csv")),
            ("112ch_full_eps020", os.path.join(dir_112, "he6d_vel_112ch_I090_full_eps020.csv")),
            ("293ch_full_eps000", os.path.join(dir_293, "he6d_vel_293ch_I090_full_eps000.csv")),
            ("293ch_full_eps020", os.path.join(dir_293, "he6d_vel_293ch_I090_full_eps020.csv")),
            ("linz_52ch_dt010", os.path.join(dir_lz, "he3d_vel_52ch_Nr512_I090.csv")),
            ("linz_52ch_dt005", os.path.join(dir_lz, "he3d_vel_52ch_Nr512_dt005_I090.csv")),
        ]:
            if os.path.isfile(path_c):
                dc = load_csv(path_c)
                if "exch_residual" in dc:
                    ex = dc["exch_residual"]
                    valid = ex >= 0.0
                    ex_v = ex[valid]
                    t_v = dc["t"][valid]
                    imax = int(np.argmax(ex_v))
                    exch_audit[tag] = {
                        "peak_exch_residual": float(ex_v[imax]),
                        "peak_time_au": float(t_v[imax]),
                        "final_exch_residual": float(ex_v[-1]),
                        "final_time_au": float(t_v[-1]),
                    }

        out_windows[win] = {
            "half_width_orders": hw,
            "per_harmonic": per_harm,
            "band_summary_eps020": band_summary,
            "diagnostics_293ch_ser_steepening": agg_293,
            "snr_tables": snr_tables,
            "band_integrated_stokes": stokes_out,
            "exchange_residual_midpulse_vs_final": exch_audit,
        }

    return out_windows


# =============================================================================
# 3. Pillar B: OOM-Safe 3D SAE qprop1e Elliptical Convergence Ladder
# =============================================================================
def run_pillar_b_sae_ladder(
    sae_out_dir: str,
    lmax_list: Sequence[int] = (3, 4, 5, 6, 8, 12, 16, 20),
    full_scan_lmax: int = 16,
    run_dt005_check: bool = True,
) -> Dict[str, Any]:
    """
    Run matched 8-cycle He 400 nm I=0.90e15 W/cm^2 3D SAE qprop1e elliptical ladder
    across l_max at eps=0.00 & 0.20, plus full 11-point eps scan at converged l_max.
    """
    ladder_rows = []
    run_telemetry = []
    peak_rss_mib = 0.0

    for lm in lmax_list:
        m0 = run_oom_safe_qprop1e(lm, 0.00, sae_out_dir, dt=0.010)
        m2 = run_oom_safe_qprop1e(lm, 0.20, sae_out_dir, dt=0.010)
        for m in (m0, m2):
            peak_rss_mib = max(peak_rss_mib, float(m.get("child_peak_rss_mib", 0.0)))
            run_telemetry.append({
                "l_max": lm, "eps": m["ellipticity"], "dt": m["dt"], "n_chan": m["n_chan"],
                "wall_s": m.get("wall_s"), "child_peak_rss_mib": m.get("child_peak_rss_mib"),
                "mem_before_kb": m.get("mem_available_before_kb"), "mem_after_kb": m.get("mem_available_after_kb"),
                "cached": m.get("cached", False),
            })

        d0, d2 = load_csv(m0["csv_path"]), load_csv(m2["csv_path"])
        sp0_h, sp2_h = compute_spectrum(d0, "hann"), compute_spectrum(d2, "hann")
        sp0_s, sp2_s = compute_spectrum(d0, "sin4"), compute_spectrum(d2, "sin4")

        def band_beta(sp0, sp2, e1, e2):
            m_b = (sp0["ev"] >= e1) & (sp0["ev"] <= e2)
            i0 = float(np.trapezoid(sp0["S0"][m_b], sp0["ev"][m_b]))
            i2 = float(np.trapezoid(sp2["S0"][m_b], sp2["ev"][m_b]))
            med0, med2 = float(np.median(sp0["S0"][m_b])), float(np.median(sp2["S0"][m_b]))
            return {
                "beta_int": math.log(i0 / max(i2, 1e-300)) / 0.04,
                "beta_med": math.log(med0 / max(med2, 1e-300)) / 0.04,
                "S0_int_eps0": i0,
                "S0_int_eps020": i2,
            }

        harms_h = {}
        harms_s = {}
        for q in (15, 17, 19, 21, 23, 25):
            o0h, o2h = harmonic_obs(sp0_h, q, 0.45), harmonic_obs(sp2_h, q, 0.45)
            o0s, o2s = harmonic_obs(sp0_s, q, 0.50), harmonic_obs(sp2_s, q, 0.50)
            harms_h[f"H{q}"] = {
                "Y0": o0h["yield"], "Y020": o2h["yield"],
                "beta02": math.log(o0h["yield"] / max(o2h["yield"], 1e-300)) / 0.04,
                "S3_over_S0": o2h["S3_over_S0"], "abs_S3_over_S0": o2h["abs_S3_over_S0"],
                "psi_deg": o2h["psi_deg"],
                "contrast_eps0": o0h["odd_to_even_contrast"],
                "contrast_eps020": o2h["odd_to_even_contrast"],
            }
            harms_s[f"H{q}"] = {
                "Y0": o0s["yield"], "Y020": o2s["yield"],
                "beta02": math.log(o0s["yield"] / max(o2s["yield"], 1e-300)) / 0.04,
                "S3_over_S0": o2s["S3_over_S0"], "abs_S3_over_S0": o2s["abs_S3_over_S0"],
                "psi_deg": o2s["psi_deg"],
            }

        stokes_55_75_h = band_stokes_invariants(sp2_h, 55.0, 75.0, [19, 21, 23], 0.45)
        stokes_50_75_h = band_stokes_invariants(sp2_h, 50.0, 75.0, [17, 19, 21, 23], 0.45)
        stokes_45_75_h = band_stokes_invariants(sp2_h, 45.0, 75.0, [15, 17, 19, 21, 23], 0.45)
        b_h17_23 = float(np.mean([harms_h[f"H{q}"]["beta02"] for q in (17, 19, 21, 23)]))
        b_h15_23_med = float(np.median([harms_h[f"H{q}"]["beta02"] for q in (15, 17, 19, 21, 23)]))

        ladder_rows.append({
            "l_max": int(lm),
            "L_param": int(lm) + 1,
            "n_chan": int(m0["n_chan"]),
            "E0_Ha": float(m0["imag_final_energy"]),
            "final_norm_eps0": float(m0["final_norm"]),
            "final_norm_eps020": float(m2["final_norm"]),
            "band_55_75_hann": band_beta(sp0_h, sp2_h, 55.0, 75.0),
            "band_55_75_sin4": band_beta(sp0_s, sp2_s, 55.0, 75.0),
            "band_50_75_hann": band_beta(sp0_h, sp2_h, 50.0, 75.0),
            "band_45_75_hann": band_beta(sp0_h, sp2_h, 45.0, 75.0),
            "H17_23_mean_beta02_hann": b_h17_23,
            "H15_23_median_beta02_hann": b_h15_23_med,
            "harmonics_hann": harms_h,
            "harmonics_sin4": harms_s,
            "stokes_55_75_hann": stokes_55_75_h,
            "stokes_50_75_hann": stokes_50_75_h,
            "stokes_45_75_hann": stokes_45_75_h,
        })

    # Optional dt=0.005 check at l_max=4 to confirm qprop1e time-step convergence
    dt_check = None
    if run_dt005_check:
        m0_dt = run_oom_safe_qprop1e(4, 0.00, sae_out_dir, dt=0.005)
        m2_dt = run_oom_safe_qprop1e(4, 0.20, sae_out_dir, dt=0.005)
        for m in (m0_dt, m2_dt):
            peak_rss_mib = max(peak_rss_mib, float(m.get("child_peak_rss_mib", 0.0)))
        sp0_dt = compute_spectrum(load_csv(m0_dt["csv_path"]), "hann")
        sp2_dt = compute_spectrum(load_csv(m2_dt["csv_path"]), "hann")
        row4 = [r for r in ladder_rows if r["l_max"] == 4][0]
        dt_diffs = {}
        for q in (15, 17, 19, 21, 23):
            o0, o2 = harmonic_obs(sp0_dt, q, 0.45), harmonic_obs(sp2_dt, q, 0.45)
            b_dt = math.log(o0["yield"] / max(o2["yield"], 1e-300)) / 0.04
            dt_diffs[f"H{q}"] = {
                "beta02_dt010": row4["harmonics_hann"][f"H{q}"]["beta02"],
                "beta02_dt005": b_dt,
                "abs_diff_beta": abs(b_dt - row4["harmonics_hann"][f"H{q}"]["beta02"]),
                "S3_dt010": row4["harmonics_hann"][f"H{q}"]["S3_over_S0"],
                "S3_dt005": o2["S3_over_S0"],
            }
        dt_check = {"l_max": 4, "dt_ref": 0.005, "dt_std": 0.010, "harmonics": dt_diffs}

    # Full 11-point eps scan at converged l_max (exact 8-cycle match to 6D TDSE!)
    eps_scan = [0.00, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50]
    scan_specs = {}
    for ev in eps_scan:
        m = run_oom_safe_qprop1e(full_scan_lmax, ev, sae_out_dir, dt=0.010)
        peak_rss_mib = max(peak_rss_mib, float(m.get("child_peak_rss_mib", 0.0)))
        scan_specs[ev] = compute_spectrum(load_csv(m["csv_path"]), "hann")

    full_scan_fits = {}
    for q in (15, 17, 19, 21, 23, 25):
        ys = [harmonic_obs(scan_specs[e], q, 0.45)["yield"] for e in eps_scan]
        a, hw = fit_alpha_multipoint(eps_scan, ys)
        s3s = [harmonic_obs(scan_specs[e], q, 0.45)["S3_over_S0"] for e in eps_scan]
        full_scan_fits[f"H{q}"] = {
            "alpha": a, "eps_half": hw,
            "Y030_over_Y0": ys[6] / max(ys[0], 1e-300),
            "Y050_over_Y0": ys[10] / max(ys[0], 1e-300),
            "rel_curve": [y / max(ys[0], 1e-300) for y in ys],
            "S3_over_S0_curve": s3s,
        }
    ser_band_ys = [
        float(np.trapezoid(
            scan_specs[e]["S0"][(scan_specs[e]["ev"] >= 55.0) & (scan_specs[e]["ev"] <= 75.0)],
            scan_specs[e]["ev"][(scan_specs[e]["ev"] >= 55.0) & (scan_specs[e]["ev"] <= 75.0)],
        ))
        for e in eps_scan
    ]
    a_band, hw_band = fit_alpha_multipoint(eps_scan, ser_band_ys)
    a_h17_23_mean = float(np.mean([full_scan_fits[f"H{q}"]["alpha"] for q in (17, 19, 21, 23)]))

    return {
        "matched_pulse_params": {
            "potential": "Tong-Lin 3D He SAE",
            "Nr": 448, "dr": 0.16, "imag_width": 28.0, "imag_vmax": 6.0, "imag_order": 4,
            "omega_au": OMEGA_400, "E0_au": E0_I090, "cycles": 8.0, "dt": 0.010,
        },
        "lmax_ladder_eps000_020": ladder_rows,
        "dt005_verification_lmax4": dt_check,
        "converged_full_eps_scan": {
            "l_max": int(full_scan_lmax),
            "eps_grid": eps_scan,
            "harmonics_hann": full_scan_fits,
            "H17_23_mean_alpha": a_h17_23_mean,
            "H17_23_mean_eps_half": math.sqrt(math.log(2.0) / a_h17_23_mean),
            "band_55_75_alpha": a_band,
            "band_55_75_eps_half": hw_band,
            "band_55_75_drop_050": ser_band_ys[0] / max(ser_band_ys[10], 1e-300),
            "band_55_75_stokes_sweep": {
                f"{e:.2f}": band_stokes_invariants(scan_specs[e], 55.0, 75.0, [19, 21, 23], 0.45)["continuous"]
                for e in eps_scan if e > 0.0
            },
        },
        "peak_child_rss_mib": round(peak_rss_mib, 3),
        "run_telemetry": run_telemetry,
    }


# =============================================================================
# 4. Pillar D: Exact Time-Origin-Invariant Complex-Time Elliptical 1e/2e-SFA
#    + 2D Semiclassical Parameter-Sensitivity Audit
# =============================================================================
def _int_kin_2d_dimless(a: complex, b: complex, kx: complex, ky: complex, se: float, se2: float) -> Tuple[complex, complex]:
    """Exact analytical dimensionless kinetic integrals (I_x, I_y) = int_a^b 2 u_{x,y}^2 d alpha."""
    tau = b - a
    ix = (
        (2.0 * kx * kx + se * se) * tau
        + 4.0 * kx * se * (np.cos(b) - np.cos(a))
        - 0.5 * se * se * (np.sin(2.0 * b) - np.sin(2.0 * a))
    )
    iy = (
        (2.0 * ky * ky + se2 * se2) * tau
        + 4.0 * ky * se2 * (np.sin(b) - np.sin(a))
        + 0.5 * se2 * se2 * (np.sin(2.0 * b) - np.sin(2.0 * a))
    )
    return complex(ix), complex(iy)


def solve_elliptical_1e_caustic(
    r1: float, eps: float, guess: Optional[Tuple[complex, complex]] = None, tol: float = 1e-13
) -> Dict[str, Any]:
    """Exact 2D elliptically polarized CW 1e-SFA complex fold caustic (constant peak I=E0^2)."""
    eps_v = float(eps)
    se = 1.0 / math.sqrt(1.0 + eps_v * eps_v)
    se2 = eps_v * se

    if guess is None:
        ai, ar = complex(_CLASSICAL_1E_SEED[0]), complex(_CLASSICAL_1E_SEED[1])
        # Homotopy in r1 first at eps=0
        n_r = max(4, int(math.ceil(math.sqrt(max(r1, 0.0)) / 0.25)))
        for k in range(1, n_r + 1):
            sub = solve_elliptical_1e_caustic(r1 * (k / n_r) ** 2, 0.0, guess=(ai, ar), tol=tol)
            ai, ar = sub["alpha_i"], sub["alpha_r"]
        if eps_v > 0.0:
            n_e = max(2, int(math.ceil(eps_v / 0.05)))
            for k in range(1, n_e + 1):
                sub = solve_elliptical_1e_caustic(r1, eps_v * k / n_e, guess=(ai, ar), tol=tol)
                ai, ar = sub["alpha_i"], sub["alpha_r"]
            return sub
        return sub

    def eval_sys(z):
        a, b = z[0], z[1]
        tau = b - a
        ca, sa = np.cos(a), np.sin(a)
        cb, sb = np.cos(b), np.sin(b)
        kx = -se * (cb - ca) / tau
        ky = -se2 * (sb - sa) / tau
        ubx, uby = kx - se * sa, ky + se2 * ca
        urx, ury = kx - se * sb, ky + se2 * cb
        eax, eay = se * ca, se2 * sa
        ebx, eby = se * cb, se2 * sb
        # Exact non-degenerate ionization condition when eps==0 to stay on physical Im(a)>0 branch
        if eps_v == 0.0 and r1 >= 0.0:
            f1 = ubx + 1j * math.sqrt(max(r1, 0.0) / 2.0)
        else:
            f1 = 2.0 * (ubx * ubx + uby * uby) + r1
        M = np.array([
            [4.0 * (ubx * (ubx / tau - eax) + uby * (uby / tau - eay)), -4.0 * (ubx * urx + uby * ury) / tau],
            [-4.0 * (ubx * urx + uby * ury) / tau, 4.0 * (urx * (urx / tau + ebx) + ury * (ury / tau + eby))],
        ], dtype=np.complex128)
        om = 2.0 * (urx * urx + ury * ury) + r1
        scale = 16.0 * max(abs(ubx), 0.1)
        F = np.array([f1, np.linalg.det(M) / scale], dtype=np.complex128)
        ix, iy = _int_kin_2d_dimless(a, b, kx, ky, se, se2)
        S = ix + iy + r1 * tau
        phi_re = float(np.real(om)) * b - S
        return F, M, om, phi_re

    z = np.array([complex(guess[0]), complex(guess[1])], dtype=np.complex128)
    h_fd = 1e-6
    for _ in range(80):
        F, M, om, phi_re = eval_sys(z)
        if float(np.max(np.abs(F))) < tol:
            break
        J = np.zeros((2, 2), dtype=np.complex128)
        for j in range(2):
            dz = np.zeros(2, dtype=np.complex128)
            dz[j] = h_fd
            J[:, j] = (eval_sys(z + dz)[0] - eval_sys(z - dz)[0]) / (2.0 * h_fd)
        step = np.linalg.solve(J, F)
        sn = float(np.max(np.abs(step)))
        z -= (1.0 if sn <= 0.3 else 0.3 / sn) * step

    F, M, om, phi_re = eval_sys(z)
    if float(np.max(np.abs(F))) > 1e-9:
        raise RuntimeError(f"1e elliptical caustic failed at r1={r1}, eps={eps_v}: |F|={np.abs(F)}")
    return {
        "r1": float(r1), "eps": eps_v,
        "alpha_i": complex(z[0]), "alpha_r": complex(z[1]),
        "omega_c_up": complex(om), "omega_c_re_up": float(np.real(om)),
        "im_phi_c_dimless": float(np.imag(phi_re)),
    }


def solve_elliptical_1e_fixed_omega(
    r1: float, omega_up: float, eps: float, guess: Tuple[complex, complex], tol: float = 1e-13
) -> Dict[str, Any]:
    """Exact 2D elliptically polarized CW 1e-SFA saddle point at FIXED real photon energy omega_up."""
    eps_v = float(eps)
    se = 1.0 / math.sqrt(1.0 + eps_v * eps_v)
    se2 = eps_v * se

    def eval_sys(z):
        a, b = z[0], z[1]
        tau = b - a
        ca, sa = np.cos(a), np.sin(a)
        cb, sb = np.cos(b), np.sin(b)
        kx = -se * (cb - ca) / tau
        ky = -se2 * (sb - sa) / tau
        ubx, uby = kx - se * sa, ky + se2 * ca
        urx, ury = kx - se * sb, ky + se2 * cb
        eax, eay = se * ca, se2 * sa
        ebx, eby = se * cb, se2 * sb
        F = np.array([
            2.0 * (ubx * ubx + uby * uby) + r1,
            omega_up - (2.0 * (urx * urx + ury * ury) + r1),
        ], dtype=np.complex128)
        M = np.array([
            [4.0 * (ubx * (ubx / tau - eax) + uby * (uby / tau - eay)), -4.0 * (ubx * urx + uby * ury) / tau],
            [-4.0 * (ubx * urx + uby * ury) / tau, 4.0 * (urx * (urx / tau + ebx) + ury * (ury / tau + eby))],
        ], dtype=np.complex128)
        ix, iy = _int_kin_2d_dimless(a, b, kx, ky, se, se2)
        S = ix + iy + r1 * tau
        phi = omega_up * b - S
        return F, M, phi, tau

    z = np.array([complex(guess[0]), complex(guess[1])], dtype=np.complex128)
    for _ in range(80):
        F, M, phi, tau = eval_sys(z)
        if float(np.max(np.abs(F))) < tol:
            break
        step = np.linalg.solve(M, F)
        sn = float(np.max(np.abs(step)))
        z -= (1.0 if sn <= 0.3 else 0.3 / sn) * step

    F, M, phi, tau = eval_sys(z)
    if float(np.max(np.abs(F))) > 1e-9:
        raise RuntimeError(f"1e elliptical fixed-omega saddle failed: |F|={np.abs(F)}")
    # Exact analytical small-eps envelope decomposition at eps=0:
    # d Phi / d(eps^2)|_{eps=0} = +I_x^(0) - I_y^(1)
    a0, b0 = z[0], z[1]
    t0 = b0 - a0
    kx0 = -(np.cos(b0) - np.cos(a0)) / t0
    ky1 = -(np.sin(b0) - np.sin(a0)) / t0
    ix0, _ = _int_kin_2d_dimless(a0, b0, kx0, 0.0, 1.0, 0.0)
    _, iy1 = _int_kin_2d_dimless(a0, b0, 0.0, ky1, 0.0, 1.0)
    return {
        "alpha_i": complex(z[0]), "alpha_r": complex(z[1]),
        "im_phi_dimless": float(np.imag(phi)),
        "det_H_mag": float(abs((tau ** 2) * np.linalg.det(M))),
        "env_im_lon_dimless": float(np.imag(ix0)),
        "env_im_trans_dimless": float(-np.imag(iy1)),
    }


def solve_elliptical_2e_caustic(
    r1: float, r2: float, eps: float, family: str = "1+2",
    guess: Optional[Tuple[complex, complex, complex]] = None, tol: float = 1e-13
) -> Dict[str, Any]:
    """
    Exact 2D elliptically polarized CW 2e-SFA complex fold caustic (matching
    he2e-iv-der-caustics/src/der_caustics.py Sec. 6, strictly time-origin-invariant).
    """
    eps_v = float(eps)
    se = 1.0 / math.sqrt(1.0 + eps_v * eps_v)
    se2 = eps_v * se

    if guess is None:
        a1_0, a2_0, ar_0 = _CLASSICAL_2E_SEEDS[family]
        a1, a2, ar = complex(a1_0), complex(a2_0), complex(ar_0)
        n_r = max(5, int(math.ceil(math.sqrt(max(r1, r2, 0.0)) / 0.25)))
        for k in range(1, n_r + 1):
            frac = (k / n_r) ** 2
            sub = solve_elliptical_2e_caustic(r1 * frac, r2 * frac, 0.0, family=family, guess=(a1, a2, ar), tol=tol)
            a1, a2, ar = sub["alpha_1"], sub["alpha_2"], sub["alpha_r"]
        if eps_v > 0.0:
            n_e = max(2, int(math.ceil(eps_v / 0.05)))
            for k in range(1, n_e + 1):
                sub = solve_elliptical_2e_caustic(r1, r2, eps_v * k / n_e, family=family, guess=(a1, a2, ar), tol=tol)
                a1, a2, ar = sub["alpha_1"], sub["alpha_2"], sub["alpha_r"]
            return sub
        return sub

    s1_sgn = -1.0 if math.cos(_CLASSICAL_2E_SEEDS[family][0]) >= 0.0 else 1.0
    s2_sgn = -1.0 if math.cos(_CLASSICAL_2E_SEEDS[family][1]) >= 0.0 else 1.0

    def eval_sys(z):
        aa1, aa2, aar = z[0], z[1], z[2]
        t1, t2 = aar - aa1, aar - aa2
        c1, s1 = np.cos(aa1), np.sin(aa1)
        c2, s2 = np.cos(aa2), np.sin(aa2)
        cr, sr = np.cos(aar), np.sin(aar)

        k1x, k1y = -se * (cr - c1) / t1, -se2 * (sr - s1) / t1
        k2x, k2y = -se * (cr - c2) / t2, -se2 * (sr - s2) / t2
        u1bx, u1by = k1x - se * s1, k1y + se2 * c1
        u1rx, u1ry = k1x - se * sr, k1y + se2 * cr
        u2bx, u2by = k2x - se * s2, k2y + se2 * c2
        u2rx, u2ry = k2x - se * sr, k2y + se2 * cr
        e1x, e1y = se * c1, se2 * s1
        e2x, e2y = se * c2, se2 * s2
        erx, ery = se * cr, se2 * sr

        if eps_v == 0.0:
            f1 = u1bx - s1_sgn * 1j * math.sqrt(max(r1, 0.0) / 2.0)
            f2 = u2bx - s2_sgn * 1j * math.sqrt(max(r2, 0.0) / 2.0)
        else:
            f1 = 2.0 * (u1bx * u1bx + u1by * u1by) + r1
            f2 = 2.0 * (u2bx * u2bx + u2by * u2by) + r2

        om = 2.0 * (u1rx * u1rx + u1ry * u1ry + u2rx * u2rx + u2ry * u2ry) + r1 + r2
        M = np.zeros((3, 3), dtype=np.complex128)
        M[0, 0] = 4.0 * (u1bx * (u1bx / t1 - e1x) + u1by * (u1by / t1 - e1y))
        M[1, 1] = 4.0 * (u2bx * (u2bx / t2 - e2x) + u2by * (u2by / t2 - e2y))
        M[0, 2] = M[2, 0] = -4.0 * (u1bx * u1rx + u1by * u1ry) / t1
        M[1, 2] = M[2, 1] = -4.0 * (u2bx * u2rx + u2by * u2ry) / t2
        M[2, 2] = 4.0 * (
            u1rx * (u1rx / t1 + erx) + u1ry * (u1ry / t1 + ery)
            + u2rx * (u2rx / t2 + erx) + u2ry * (u2ry / t2 + ery)
        )
        scale_d = max(64.0 * max(abs(u1bx * u2bx), 0.05), 1.0)
        F = np.array([f1, f2, np.linalg.det(M) / scale_d], dtype=np.complex128)
        ix1, iy1 = _int_kin_2d_dimless(aa1, aar, k1x, k1y, se, se2)
        ix2, iy2 = _int_kin_2d_dimless(aa2, aar, k2x, k2y, se, se2)
        S_tot = ix1 + iy1 + r1 * t1 + ix2 + iy2 + r2 * t2
        phi_re = float(np.real(om)) * aar - S_tot
        return F, M, om, phi_re

    z = np.array([complex(guess[0]), complex(guess[1]), complex(guess[2])], dtype=np.complex128)
    h_fd = 1e-6
    for _ in range(80):
        F, M, om, phi_re = eval_sys(z)
        if float(np.max(np.abs(F))) < tol:
            break
        J = np.zeros((3, 3), dtype=np.complex128)
        for j in range(3):
            dz = np.zeros(3, dtype=np.complex128)
            dz[j] = h_fd
            J[:, j] = (eval_sys(z + dz)[0] - eval_sys(z - dz)[0]) / (2.0 * h_fd)
        step = np.linalg.solve(J, F)
        sn = float(np.max(np.abs(step)))
        z -= (1.0 if sn <= 0.3 else 0.3 / sn) * step

    F, M, om, phi_re = eval_sys(z)
    if float(np.max(np.abs(F))) > 1e-9:
        raise RuntimeError(f"2e elliptical caustic failed at eps={eps_v}, {family}: |F|={np.abs(F)}")
    return {
        "family": family, "r1": float(r1), "r2": float(r2), "eps": eps_v,
        "alpha_1": complex(z[0]), "alpha_2": complex(z[1]), "alpha_r": complex(z[2]),
        "omega_c_up": complex(om), "omega_c_re_up": float(np.real(om)),
        "im_phi_c_dimless": float(np.imag(phi_re)),
    }


def solve_elliptical_2e_fixed_omega(
    r1: float, r2: float, omega_up: float, eps: float,
    guess: Tuple[complex, complex, complex], tol: float = 1e-13
) -> Dict[str, Any]:
    """Exact 2D elliptically polarized CW 2e-SFA saddle point at FIXED real photon energy omega_up."""
    eps_v = float(eps)
    se = 1.0 / math.sqrt(1.0 + eps_v * eps_v)
    se2 = eps_v * se

    def eval_sys(z):
        aa1, aa2, aar = z[0], z[1], z[2]
        t1, t2 = aar - aa1, aar - aa2
        c1, s1 = np.cos(aa1), np.sin(aa1)
        c2, s2 = np.cos(aa2), np.sin(aa2)
        cr, sr = np.cos(aar), np.sin(aar)
        k1x, k1y = -se * (cr - c1) / t1, -se2 * (sr - s1) / t1
        k2x, k2y = -se * (cr - c2) / t2, -se2 * (sr - s2) / t2
        u1bx, u1by = k1x - se * s1, k1y + se2 * c1
        u1rx, u1ry = k1x - se * sr, k1y + se2 * cr
        u2bx, u2by = k2x - se * s2, k2y + se2 * c2
        u2rx, u2ry = k2x - se * sr, k2y + se2 * cr
        e1x, e1y = se * c1, se2 * s1
        e2x, e2y = se * c2, se2 * s2
        erx, ery = se * cr, se2 * sr
        F = np.array([
            2.0 * (u1bx * u1bx + u1by * u1by) + r1,
            2.0 * (u2bx * u2bx + u2by * u2by) + r2,
            omega_up - (2.0 * (u1rx * u1rx + u1ry * u1ry + u2rx * u2rx + u2ry * u2ry) + r1 + r2),
        ], dtype=np.complex128)
        M = np.zeros((3, 3), dtype=np.complex128)
        M[0, 0] = 4.0 * (u1bx * (u1bx / t1 - e1x) + u1by * (u1by / t1 - e1y))
        M[1, 1] = 4.0 * (u2bx * (u2bx / t2 - e2x) + u2by * (u2by / t2 - e2y))
        M[0, 2] = M[2, 0] = -4.0 * (u1bx * u1rx + u1by * u1ry) / t1
        M[1, 2] = M[2, 1] = -4.0 * (u2bx * u2rx + u2by * u2ry) / t2
        M[2, 2] = 4.0 * (
            u1rx * (u1rx / t1 + erx) + u1ry * (u1ry / t1 + ery)
            + u2rx * (u2rx / t2 + erx) + u2ry * (u2ry / t2 + ery)
        )
        ix1, iy1 = _int_kin_2d_dimless(aa1, aar, k1x, k1y, se, se2)
        ix2, iy2 = _int_kin_2d_dimless(aa2, aar, k2x, k2y, se, se2)
        phi = omega_up * aar - (ix1 + iy1 + r1 * t1 + ix2 + iy2 + r2 * t2)
        return F, M, phi, t1, t2

    z = np.array([complex(guess[0]), complex(guess[1]), complex(guess[2])], dtype=np.complex128)
    for _ in range(80):
        F, M, phi, t1, t2 = eval_sys(z)
        if float(np.max(np.abs(F))) < tol:
            break
        step = np.linalg.solve(M, F)
        sn = float(np.max(np.abs(step)))
        z -= (1.0 if sn <= 0.3 else 0.3 / sn) * step

    F, M, phi, t1, t2 = eval_sys(z)
    if float(np.max(np.abs(F))) > 1e-9:
        raise RuntimeError(f"2e elliptical fixed-omega saddle failed at om={omega_up}, eps={eps_v}: |F|={np.abs(F)}")

    # Exact analytical small-eps envelope theorem decomposition: dPhi/d(eps^2)|_{eps=0} = sum_j (Ix_j^(0) - Iy_j^(1))
    a1, a2, ar = z[0], z[1], z[2]
    env_lon_j, env_tr_j = [], []
    for aj in (a1, a2):
        tj = ar - aj
        kx0 = -(np.cos(ar) - np.cos(aj)) / tj
        ky1 = -(np.sin(ar) - np.sin(aj)) / tj
        ix0, _ = _int_kin_2d_dimless(aj, ar, kx0, 0.0, 1.0, 0.0)
        _, iy1 = _int_kin_2d_dimless(aj, ar, 0.0, ky1, 0.0, 1.0)
        env_lon_j.append(float(np.imag(ix0)))
        env_tr_j.append(float(-np.imag(iy1)))

    return {
        "alpha_1": complex(a1), "alpha_2": complex(a2), "alpha_r": complex(ar),
        "im_phi_dimless": float(np.imag(phi)),
        "det_H_mag": float(abs((t1 * t2) ** 2 * np.linalg.det(M))),
        "env_im_lon_e1": env_lon_j[0], "env_im_lon_e2": env_lon_j[1],
        "env_im_trans_e1": env_tr_j[0], "env_im_trans_e2": env_tr_j[1],
    }


def _short_branch_seed_from_caustic_1e(c0: Dict[str, Any], omega_up: float, r1: float) -> Tuple[complex, complex]:
    """Step slightly below caustic onto the physical short-trajectory saddle branch."""
    om_c = c0["omega_c_re_up"]
    # Perturb slightly into plateau (Im(ar) < 0 -> shorter excursion time Re(ar) < Re(ar_c))
    ai, ar = c0["alpha_i"] + 0.04, c0["alpha_r"] - 0.12 - 0.03j
    # Homotopy from om_c - 0.05 down/up to omega_up
    om_start = om_c - 0.05
    s = solve_elliptical_1e_fixed_omega(r1, om_start, 0.0, (ai, ar))
    ai, ar = s["alpha_i"], s["alpha_r"]
    n_st = max(4, int(math.ceil(abs(omega_up - om_start) / 0.15)))
    for k in range(1, n_st + 1):
        om_k = om_start + (omega_up - om_start) * k / n_st
        s = solve_elliptical_1e_fixed_omega(r1, om_k, 0.0, (ai, ar))
        ai, ar = s["alpha_i"], s["alpha_r"]
    return ai, ar


def _short_branch_seed_from_caustic_2e(c0: Dict[str, Any], omega_up: float, r1: float, r2: float) -> Tuple[complex, complex, complex]:
    """Step from 2e fold caustic to fixed real photon energy on the dominant short-return branch."""
    om_c = c0["omega_c_re_up"]
    # Step to om_c + 0.02 (just past caustic, unique physical decaying saddle with Im(ar) > 0) or below
    if omega_up >= om_c - 0.02:
        om_start = om_c + 0.05
        a1, a2, ar = c0["alpha_1"] + 0.01j, c0["alpha_2"] + 0.01j, c0["alpha_r"] + 0.05j
        s = solve_elliptical_2e_fixed_omega(r1, r2, om_start, 0.0, (a1, a2, ar))
        a1, a2, ar = s["alpha_1"], s["alpha_2"], s["alpha_r"]
    else:
        om_start = om_c - 0.06
        a1, a2, ar = c0["alpha_1"] + 0.02, c0["alpha_2"] + 0.03, c0["alpha_r"] - 0.10 - 0.02j
        s = solve_elliptical_2e_fixed_omega(r1, r2, om_start, 0.0, (a1, a2, ar))
        a1, a2, ar = s["alpha_1"], s["alpha_2"], s["alpha_r"]
    n_st = max(4, int(math.ceil(abs(omega_up - om_start) / 0.15)))
    for k in range(1, n_st + 1):
        om_k = om_start + (omega_up - om_start) * k / n_st
        s = solve_elliptical_2e_fixed_omega(r1, r2, om_k, 0.0, (a1, a2, ar))
        a1, a2, ar = s["alpha_1"], s["alpha_2"], s["alpha_r"]
    return a1, a2, ar


def run_pillar_d_quantum_sfa_and_sc_sensitivity() -> Dict[str, Any]:
    eps_fit = [0.00, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30]
    scale_au = UP_I090_AU / OMEGA_400
    r1 = IP1_NIST_EV / UP_I090_EV
    r2 = IP2_NIST_EV / UP_I090_EV

    # 1. Exact 1e-SFA elliptical scan (caustic-tracking + fixed H21=65.1 eV)
    c1e_0 = solve_elliptical_1e_caustic(r1, 0.0)
    caustic_1e_im = []
    g1 = (c1e_0["alpha_i"], c1e_0["alpha_r"])
    for ev in eps_fit:
        sol = solve_elliptical_1e_caustic(r1, ev, guess=g1)
        g1 = (sol["alpha_i"], sol["alpha_r"])
        caustic_1e_im.append(sol["im_phi_c_dimless"])
    y1e_caust = [math.exp(-2.0 * scale_au * (im - caustic_1e_im[0])) for im in caustic_1e_im]
    a1e_caust, hw1e_caust = fit_alpha_multipoint(eps_fit, y1e_caust)

    # Fixed H21 (65.1 eV) and H19 (58.9 eV) 1e-SFA short trajectory
    fixed_1e = {}
    for lbl, e_ev in (("H19_58p9eV", 19 * H1_EV), ("H21_65p1eV", 21 * H1_EV), ("cutoff_ReOmC", c1e_0["omega_c_re_up"] * UP_I090_EV)):
        om_up = e_ev / UP_I090_EV
        if lbl == "cutoff_ReOmC":
            seed = (c1e_0["alpha_i"], c1e_0["alpha_r"])
            # Slightly above caustic (+0.03 Up) to stay off exact det(M)=0 singularity for Newton
            om_up = c1e_0["omega_c_re_up"] + 0.03
            seed = (c1e_0["alpha_i"] + 0.01j, c1e_0["alpha_r"] + 0.04j)
            s0 = solve_elliptical_1e_fixed_omega(r1, om_up, 0.0, seed)
            seed = (s0["alpha_i"], s0["alpha_r"])
        else:
            seed = _short_branch_seed_from_caustic_1e(c1e_0, om_up, r1)
            s0 = solve_elliptical_1e_fixed_omega(r1, om_up, 0.0, seed)
        # Verify exact time-origin invariance (+2*pi shift)
        s0_sh = solve_elliptical_1e_fixed_omega(r1, om_up, 0.0, (s0["alpha_i"] + 2 * math.pi, s0["alpha_r"] + 2 * math.pi))
        ti_err = abs(s0["im_phi_dimless"] - s0_sh["im_phi_dimless"])
        # Small-eps envelope theorem cross-check (eps=0.005)
        s_tiny = solve_elliptical_1e_fixed_omega(r1, om_up, 0.005, (s0["alpha_i"], s0["alpha_r"]))
        alpha_num_0 = 2.0 * scale_au * (s_tiny["im_phi_dimless"] - s0["im_phi_dimless"]) / (0.005 ** 2)
        alpha_env_lon = 2.0 * scale_au * s0["env_im_lon_dimless"]
        alpha_env_tr = 2.0 * scale_au * s0["env_im_trans_dimless"]
        alpha_env_tot = alpha_env_lon + alpha_env_tr

        g = (s0["alpha_i"], s0["alpha_r"])
        ims, dets = [], []
        for ev in eps_fit:
            ss = solve_elliptical_1e_fixed_omega(r1, om_up, ev, g)
            g = (ss["alpha_i"], ss["alpha_r"])
            ims.append(ss["im_phi_dimless"])
            dets.append(ss["det_H_mag"])
        y_exp = [math.exp(-2.0 * scale_au * (im - ims[0])) for im in ims]
        y_full = [ye * (dets[0] / d) for ye, d in zip(y_exp, dets)]
        a_exp, hw_exp = fit_alpha_multipoint(eps_fit, y_exp)
        a_full, hw_full = fit_alpha_multipoint(eps_fit, y_full)
        fixed_1e[lbl] = {
            "energy_eV": om_up * UP_I090_EV,
            "alpha_exp_fit030": a_exp, "eps_half_exp": hw_exp,
            "alpha_full_hessian_fit030": a_full, "eps_half_full": hw_full,
            "alpha_eps0_envelope_total": alpha_env_tot,
            "alpha_eps0_envelope_trans": alpha_env_tr,
            "alpha_eps0_envelope_lon": alpha_env_lon,
            "trans_fraction_pct": 100.0 * alpha_env_tr / max(alpha_env_tot, 1e-12),
            "lon_fraction_pct": 100.0 * alpha_env_lon / max(alpha_env_tot, 1e-12),
            "envelope_vs_fd005_rel_err": abs(alpha_env_tot - alpha_num_0) / max(abs(alpha_env_tot), 1e-12),
            "time_origin_shift_2pi_err": ti_err,
        }

    # 2. Exact 2e-SFA elliptical scans for ALL 3 families (1+2, 1+3, 1+1)
    sfa_2e = {}
    for fam in ("1+2", "1+3", "1+1"):
        c0 = solve_elliptical_2e_caustic(r1, r2, 0.0, family=fam)
        # (a) Caustic-tracking curve across eps in [0, 0.30]
        g = (c0["alpha_1"], c0["alpha_2"], c0["alpha_r"])
        im_c, om_c_list = [], []
        for ev in eps_fit:
            sol = solve_elliptical_2e_caustic(r1, r2, ev, family=fam, guess=g)
            g = (sol["alpha_1"], sol["alpha_2"], sol["alpha_r"])
            im_c.append(sol["im_phi_c_dimless"])
            om_c_list.append(sol["omega_c_re_up"] * UP_I090_EV)
        y_caust = [math.exp(-2.0 * scale_au * (im - im_c[0])) for im in im_c]
        a_caust, hw_caust = fit_alpha_multipoint(eps_fit, y_caust)

        # (b) Fixed real photon energy just above linear caustic (Re(Om_c(0)) + 0.04 Up) AND plateau point (-0.5 Up)
        om_cut = c0["omega_c_re_up"] + 0.04
        om_plat = c0["omega_c_re_up"] - 0.50
        fixed_pts = {}
        for plbl, om_target in (("near_caustic", om_cut), ("plateau_below_caustic", om_plat)):
            seed = _short_branch_seed_from_caustic_2e(c0, om_target, r1, r2)
            s0 = solve_elliptical_2e_fixed_omega(r1, r2, om_target, 0.0, seed)
            s0_sh = solve_elliptical_2e_fixed_omega(
                r1, r2, om_target, 0.0,
                (s0["alpha_1"] + 2 * math.pi, s0["alpha_2"] + 2 * math.pi, s0["alpha_r"] + 2 * math.pi),
            )
            ti_err = abs(s0["im_phi_dimless"] - s0_sh["im_phi_dimless"])
            s_tiny = solve_elliptical_2e_fixed_omega(r1, r2, om_target, 0.005, (s0["alpha_1"], s0["alpha_2"], s0["alpha_r"]))
            alpha_num_0 = 2.0 * scale_au * (s_tiny["im_phi_dimless"] - s0["im_phi_dimless"]) / (0.005 ** 2)
            a_lon = 2.0 * scale_au * (s0["env_im_lon_e1"] + s0["env_im_lon_e2"])
            a_tr = 2.0 * scale_au * (s0["env_im_trans_e1"] + s0["env_im_trans_e2"])
            a_tot = a_lon + a_tr

            gg = (s0["alpha_1"], s0["alpha_2"], s0["alpha_r"])
            ims, dets = [], []
            for ev in eps_fit:
                ss = solve_elliptical_2e_fixed_omega(r1, r2, om_target, ev, gg)
                gg = (ss["alpha_1"], ss["alpha_2"], ss["alpha_r"])
                ims.append(ss["im_phi_dimless"])
                dets.append(ss["det_H_mag"])
            y_exp = [math.exp(-2.0 * scale_au * (im - ims[0])) for im in ims]
            y_full = [ye * (dets[0] / d) for ye, d in zip(y_exp, dets)]
            a_exp, hw_exp = fit_alpha_multipoint(eps_fit, y_exp)
            a_full, hw_full = fit_alpha_multipoint(eps_fit, y_full)
            fixed_pts[plbl] = {
                "energy_eV": om_target * UP_I090_EV,
                "alpha_exp_fit030": a_exp, "eps_half_exp": hw_exp,
                "alpha_full_hessian_fit030": a_full, "eps_half_full": hw_full,
                "Y030_over_Y0_exp": y_exp[6],
                "alpha_eps0_envelope_total": a_tot,
                "alpha_eps0_envelope_trans": a_tr,
                "alpha_eps0_envelope_lon": a_lon,
                "alpha_eps0_e1_trans": 2.0 * scale_au * s0["env_im_trans_e1"],
                "alpha_eps0_e2_trans": 2.0 * scale_au * s0["env_im_trans_e2"],
                "alpha_eps0_e1_lon": 2.0 * scale_au * s0["env_im_lon_e1"],
                "alpha_eps0_e2_lon": 2.0 * scale_au * s0["env_im_lon_e2"],
                "trans_fraction_pct": 100.0 * a_tr / max(a_tot, 1e-12),
                "lon_fraction_pct": 100.0 * a_lon / max(a_tot, 1e-12),
                "envelope_vs_fd005_rel_err": abs(a_tot - alpha_num_0) / max(abs(a_tot), 1e-12),
                "time_origin_shift_2pi_err": ti_err,
            }

        sfa_2e[fam] = {
            "caustic_eps0_eV": c0["omega_c_re_up"] * UP_I090_EV,
            "caustic_eps030_eV": om_c_list[-1],
            "caustic_tracking_alpha_fit030": a_caust,
            "caustic_tracking_eps_half": hw_caust,
            "caustic_tracking_Y030_over_Y0": y_caust[6],
            "fixed_energy": fixed_pts,
        }

    # 3. 2D Semiclassical Parameter-Sensitivity Audit (preempting Referee B!)
    import semiclassical_2e_ellip as sc2e

    sc_base = sc2e.solve_2e_der_ellipticity(OMEGA_400, E0_I090, eps_fit)
    cases = {"1+2": sc_base["case2_phases"], "1+3": sc_base["case3_phases"], "1+1": sc_base["case1_phases"]}

    def eval_sc_variant(case_dict, soft_a=0.8, rex_mode="clamped", n_steps=400, b_core=0.0):
        p1, p2, pr = case_dict["phi1"], case_dict["phi2"], case_dict["phi_r"]
        dp1, dp2 = pr - p1, pr - p2
        t1, t2, tr = p1 / OMEGA_400, p2 / OMEGA_400, pr / OMEGA_400
        wtots, wtrs, wlons = [], [], []
        for eps in eps_fit:
            s = E0_I090 / math.sqrt(1.0 + eps * eps)
            Ex1, Ey1 = sc2e.field_xy(t1, E0_I090, OMEGA_400, eps)
            Ex2, Ey2 = sc2e.field_xy(t2, E0_I090, OMEGA_400, eps)
            Em1, Em2 = math.hypot(Ex1, Ey1), math.hypot(Ex2, Ey2)
            vy1 = -(s * eps / OMEGA_400) * ((math.sin(pr) - math.sin(p1)) / dp1 - math.cos(p1))
            vy2 = -(s * eps / OMEGA_400) * ((math.sin(pr) - math.sin(p2)) / dp2 - math.cos(p2))

            def rk4_custom(v1, v2):
                if rex_mode == "clamped":
                    r1_x, r1_y = -math.copysign(min(3.0, IP1_SC_AU / max(Em1, 0.05)), Ex1), 0.0
                    r2_x, r2_y = -math.copysign(min(2.5, IP2_SC_AU / max(Em2, 0.05)), Ex2), 0.0
                elif rex_mode == "unclamped":
                    r1_x, r1_y = -math.copysign(IP1_SC_AU / max(Em1, 0.05), Ex1), 0.0
                    r2_x, r2_y = -math.copysign(IP2_SC_AU / max(Em2, 0.05), Ex2), 0.0
                elif rex_mode == "unclamped_rotated":
                    r1_m = IP1_SC_AU / max(Em1, 0.05)
                    r2_m = IP2_SC_AU / max(Em2, 0.05)
                    r1_x, r1_y = -r1_m * Ex1 / max(Em1, 1e-9), -r1_m * Ey1 / max(Em1, 1e-9)
                    r2_x, r2_y = -r2_m * Ex2 / max(Em2, 1e-9), -r2_m * Ey2 / max(Em2, 1e-9)
                elif rex_mode == "clamped_rotated":
                    r1_m = min(3.0, IP1_SC_AU / max(Em1, 0.05))
                    r2_m = min(2.5, IP2_SC_AU / max(Em2, 0.05))
                    r1_x, r1_y = -r1_m * Ex1 / max(Em1, 1e-9), -r1_m * Ey1 / max(Em1, 1e-9)
                    r2_x, r2_y = -r2_m * Ex2 / max(Em2, 1e-9), -r2_m * Ey2 / max(Em2, 1e-9)
                elif rex_mode == "zero":
                    r1_x, r1_y, r2_x, r2_y = 0.0, 0.0, 0.0, 0.0
                elif rex_mode == "cap6":
                    r1_x, r1_y = -math.copysign(min(6.0, IP1_SC_AU / max(Em1, 0.05)), Ex1), 0.0
                    r2_x, r2_y = -math.copysign(min(6.0, IP2_SC_AU / max(Em2, 0.05)), Ex2), 0.0
                else:
                    raise ValueError(rex_mode)
                st = np.array([r1_x, r1_y, 0.0, v1, 0.0, 0.0, 0.0, 0.0], dtype=float)
                def d1(t, s1):
                    ex, ey = sc2e.field_xy(t, E0_I090, OMEGA_400, eps)
                    return np.array([s1[2], s1[3], -ex, -ey, 0.0, 0.0, 0.0, 0.0])
                def d2(t, s2):
                    ex, ey = sc2e.field_xy(t, E0_I090, OMEGA_400, eps)
                    dx, dy = s2[0] - s2[4], s2[1] - s2[5]
                    inv_d3 = 1.0 / ((dx * dx + dy * dy + soft_a * soft_a) ** 1.5)
                    return np.array([s2[2], s2[3], -ex + dx * inv_d3, -ey + dy * inv_d3,
                                     s2[6], s2[7], -ex - dx * inv_d3, -ey - dy * inv_d3])
                span = max(tr - t1, 1e-12)
                if t2 > t1:
                    n1 = max(20, int(round(n_steps * (t2 - t1) / span)))
                    dt1 = (t2 - t1) / n1
                    tt = t1
                    for _ in range(n1):
                        k1 = d1(tt, st); k2 = d1(tt + 0.5 * dt1, st + 0.5 * dt1 * k1)
                        k3 = d1(tt + 0.5 * dt1, st + 0.5 * dt1 * k2); k4 = d1(tt + dt1, st + dt1 * k3)
                        st = st + (dt1 / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4); tt += dt1
                st[4] = r2_x; st[5] = r2_y; st[6] = 0.0; st[7] = v2
                n2 = max(40, int(round(n_steps * (tr - t2) / span)))
                dt2 = (tr - t2) / n2
                tt = t2
                for _ in range(n2):
                    k1 = d2(tt, st); k2 = d2(tt + 0.5 * dt2, st + 0.5 * dt2 * k1)
                    k3 = d2(tt + 0.5 * dt2, st + 0.5 * dt2 * k2); k4 = d2(tt + dt2, st + dt2 * k3)
                    st = st + (dt2 / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4); tt += dt2
                return st

            if eps > 0.0:
                for _ in range(25):
                    st0 = rk4_custom(vy1, vy2)
                    # Optional finite core return tolerance: target sign-aligned boundary +-b_core minimizing |vy|
                    tgt1 = math.copysign(b_core, -vy1) if b_core > 0 else 0.0
                    tgt2 = math.copysign(b_core, -vy2) if b_core > 0 else 0.0
                    f0 = np.array([st0[1] - tgt1, st0[5] - tgt2])
                    if float(np.linalg.norm(f0)) <= 1e-9:
                        break
                    dv = 1e-6
                    st1 = rk4_custom(vy1 + dv, vy2)
                    st2 = rk4_custom(vy1, vy2 + dv)
                    J = np.column_stack([(np.array([st1[1], st1[5]]) - np.array([st0[1], st0[5]])) / dv,
                                         (np.array([st2[1], st2[5]]) - np.array([st0[1], st0[5]])) / dv])
                    delta = np.linalg.solve(J, -f0)
                    vy1 += float(delta[0]); vy2 += float(delta[1])

            wtr = math.exp(-math.sqrt(2 * IP1_SC_AU) * vy1 * vy1 / Em1 - math.sqrt(2 * IP2_SC_AU) * vy2 * vy2 / Em2)
            wlo = math.exp(-2 * (2 * IP1_SC_AU) ** 1.5 / (3 * Em1) - 2 * (2 * IP2_SC_AU) ** 1.5 / (3 * Em2))
            wtots.append(wtr * wlo); wtrs.append(wtr); wlons.append(wlo)
        a_tot, hw_tot = fit_alpha_multipoint(eps_fit, wtots)
        a_tr, _ = fit_alpha_multipoint(eps_fit, wtrs)
        a_lo, _ = fit_alpha_multipoint(eps_fit, wlons)
        return {"alpha": a_tot, "eps_half": hw_tot, "alpha_trans": a_tr, "alpha_lon": a_lo,
                "trans_pct": 100.0 * a_tr / a_tot, "lon_pct": 100.0 * a_lo / a_tot}

    sc_sens = {
        "soft_a_sweep": {
            f"a_{sa:.1f}": {fam: eval_sc_variant(cases[fam], soft_a=sa) for fam in ("1+2", "1+3", "1+1")}
            for sa in (0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.6, 2.5)
        },
        "r_ex_mode_sweep": {
            mode: {fam: eval_sc_variant(cases[fam], rex_mode=mode) for fam in ("1+2", "1+3", "1+1")}
            for mode in ("clamped", "clamped_rotated", "cap6", "unclamped", "unclamped_rotated", "zero")
        },
        "finite_core_radius_b_sweep": {
            f"b_{bc:.2f}": {fam: eval_sc_variant(cases[fam], b_core=bc) for fam in ("1+2", "1+3", "1+1")}
            for bc in (0.0, 0.25, 0.50)
        },
    }

    # 4. Quantum Complex-Time Elliptical 1e/2e-SFA Intensity Scaling Ladder (0.90 -> 2.25e15 W/cm^2)
    sfa_intensity_ladder = {}
    for I_15 in (0.90, 1.20, 1.50, 1.70, 2.00, 2.25):
        E0_I = math.sqrt((I_15 * 1e15) / I_AU_WCM2)
        Up_I_au = (E0_I ** 2) / (4.0 * OMEGA_400 ** 2)
        Up_I_eV = Up_I_au * HA_EV
        sc_I = Up_I_au / OMEGA_400
        r1_I, r2_I = IP1_NIST_EV / Up_I_eV, IP2_NIST_EV / Up_I_eV

        c1_I = solve_elliptical_1e_caustic(r1_I, 0.0)
        g1_I = (c1_I["alpha_i"], c1_I["alpha_r"])
        im1_I = []
        for ev in eps_fit:
            s1_I = solve_elliptical_1e_caustic(r1_I, ev, guess=g1_I)
            g1_I = (s1_I["alpha_i"], s1_I["alpha_r"])
            im1_I.append(s1_I["im_phi_c_dimless"])
        a1_I, hw1_I = fit_alpha_multipoint(eps_fit, [math.exp(-2.0 * sc_I * (x - im1_I[0])) for x in im1_I])

        row_I = {
            "I_1e15_Wcm2": I_15, "E0_au": E0_I, "Up_eV": Up_I_eV,
            "SER_caustic_eV": c1_I["omega_c_re_up"] * Up_I_eV,
            "SER_alpha": a1_I, "SER_eps_half": hw1_I,
            "SER_ideal_qwp_fwhm_deg": 2.0 * math.degrees(math.atan(hw1_I)),
        }
        for fam in ("1+2", "1+3", "1+1"):
            c2_I = solve_elliptical_2e_caustic(r1_I, r2_I, 0.0, family=fam)
            g2_I = (c2_I["alpha_1"], c2_I["alpha_2"], c2_I["alpha_r"])
            im2_I = []
            for ev in eps_fit:
                s2_I = solve_elliptical_2e_caustic(r1_I, r2_I, ev, family=fam, guess=g2_I)
                g2_I = (s2_I["alpha_1"], s2_I["alpha_2"], s2_I["alpha_r"])
                im2_I.append(s2_I["im_phi_c_dimless"])
            a2_I, hw2_I = fit_alpha_multipoint(eps_fit, [math.exp(-2.0 * sc_I * (x - im2_I[0])) for x in im2_I])
            row_I[f"DER_{fam}"] = {
                "caustic_eV": c2_I["omega_c_re_up"] * Up_I_eV,
                "alpha": a2_I, "eps_half": hw2_I,
                "ideal_qwp_fwhm_deg": 2.0 * math.degrees(math.atan(hw2_I)),
                "alpha_ratio_vs_SER": a2_I / a1_I,
                "eps_half_ratio_vs_SER": hw2_I / hw1_I,
            }
        sfa_intensity_ladder[f"I_{I_15:.2f}"] = row_I

    return {
        "params": {"omega_au": OMEGA_400, "E0_au": E0_I090, "Up_eV": UP_I090_EV, "r1": r1, "r2": r2},
        "quantum_1e_sfa_elliptical": {
            "caustic_eps0_eV": c1e_0["omega_c_re_up"] * UP_I090_EV,
            "caustic_tracking_alpha_fit030": a1e_caust,
            "caustic_tracking_eps_half": hw1e_caust,
            "fixed_energy": fixed_1e,
        },
        "quantum_2e_sfa_elliptical": sfa_2e,
        "quantum_sfa_intensity_scaling_090_to_225": sfa_intensity_ladder,
        "semiclassical_2d_parameter_sensitivity": sc_sens,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="P2 Deep Diagnostics & Referee-Proofing Engine.")
    ap.add_argument("--data-root", default=DEFAULT_DATA_ROOT)
    ap.add_argument("--sae-10cyc-dir", default=DEFAULT_SAE_10CYC_DIR)
    ap.add_argument("--out-json", default=str(REPO_ROOT / "results" / "zerg_audit" / "p2_deep_diagnostics.json"))
    ap.add_argument("--sae-ladder-dir", default=str(REPO_ROOT / "results" / "zerg_audit" / "sae_ladder"))
    ap.add_argument("--lmax-list", default="3,4,5,6,8,12,16,31")
    ap.add_argument("--full-scan-lmax", type=int, default=12)
    ap.add_argument("--skip-sae", action="store_true")
    args = ap.parse_args()

    t_start = time.monotonic()
    mem_start_kb = read_mem_available_kb()

    print("[Pillar A & C] Auditing 112ch/293ch/Kmax=0/SAE harmonics & band-integrated Stokes invariants...")
    pillar_ac = run_pillar_a_existing_csv_audit(args.data_root, args.sae_10cyc_dir)

    pillar_b = None
    if not args.skip_sae:
        lmax_vals = [int(x.strip()) for x in args.lmax_list.split(",") if x.strip()]
        print(f"[Pillar B] Running OOM-safe 3D SAE qprop1e ladder l_max={lmax_vals} + full eps scan at l_max={args.full_scan_lmax}...")
        pillar_b = run_pillar_b_sae_ladder(args.sae_ladder_dir, lmax_list=lmax_vals, full_scan_lmax=args.full_scan_lmax)

    print("[Pillar D] Running exact complex-time elliptical 1e/2e-SFA cross-check & 2D SC sensitivity audit...")
    pillar_d = run_pillar_d_quantum_sfa_and_sc_sensitivity()

    mem_end_kb = read_mem_available_kb()
    self_vmhwm_mib = read_self_vmhwm_mib()
    self_ru_mib = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0
    child_rss_mib = float(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss) / 1024.0
    child_wait4_peak_mib = float(pillar_b["peak_child_rss_mib"]) if pillar_b else 0.0
    peak_rss_mib = max(self_vmhwm_mib, child_wait4_peak_mib)

    report = {
        "schema_version": "1.0",
        "tool": "scripts/p2_deep_diagnostics.py",
        "pillar_a_and_c_existing_6d_audit_and_stokes": pillar_ac,
        "pillar_b_3d_sae_lmax_convergence_ladder": pillar_b,
        "pillar_d_quantum_elliptical_sfa_and_sc_sensitivity": pillar_d,
        "oom_telemetry": {
            "mem_available_start_kb": mem_start_kb,
            "mem_available_end_kb": mem_end_kb,
            "min_mem_available_required_kb": MIN_MEM_AVAIL_KB,
            "prlimit_as_bytes": PRLIMIT_AS_BYTES,
            "self_vmhwm_mib": round(self_vmhwm_mib, 3),
            "self_ru_maxrss_mib": round(self_ru_mib, 3),
            "child_wait4_peak_rss_mib": round(child_wait4_peak_mib, 3),
            "child_ru_maxrss_mib": round(child_rss_mib, 3),
            "overall_peak_rss_mib": round(peak_rss_mib, 3),
            "total_wall_s": round(time.monotonic() - t_start, 2),
        },
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"[DONE] Saved -> {args.out_json} | peak_rss={peak_rss_mib:.2f} MiB | wall={report['oom_telemetry']['total_wall_s']:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
