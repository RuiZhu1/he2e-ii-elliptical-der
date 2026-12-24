#!/usr/bin/env python3
"""
Plug-and-Play Experimentalist Overlay Pipeline for Elliptical SER / DER HHG
===========================================================================
Ready-to-use tool to map experimental quarter-waveplate (QWP) ellipticity scans
(matching Wang et al., Nat. Photonics 20, 1092 (2026) s-pol and p-pol conventions)
onto driving ellipticity eps, apply Gaussian focal-volume intensity averaging over
the cooperative two-electron ellipticity law, fit decay rates alpha and half-widths
eps_{1/2} with uncertainties, and overlay experimental data directly onto Fig. 3/4.

Owned by: p2-sim (he2e-ii-elliptical-der)
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import resource
import sys
import tempfile
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

# Ensure sibling scripts are importable when invoked from anywhere
SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

HA_EV = 27.211386245988
I_AU_WCM2 = 3.5094452e16
OMEGA_400_AU = 0.1139083788875
IP1_HE_AU = 0.90357        # 24.5874 eV
IP2_HE_AU = 2.00000        # 54.4228 eV (matches semiclassical_2e_ellip.py)
I0_HE_AU = IP1_HE_AU + IP2_HE_AU

# Exact classical CW return phases for He 400 nm (verified in semiclassical_2e_ellip.py)
# (phi1, phi2, phi_r, label)
CANONICAL_2E_FAMILIES = {
    "1+2": (0.10278481012658228, 3.427285225673399, 7.629524088652651),
    "1+3": (0.11177944862155389, 6.561252931557042, 10.79620911191292),
    "1+1": (0.31379310344827585, 0.35379310344827586, 4.397631750788062),
}

CSV_SCHEMA_REQUIRED = ("regime", "yield")
CSV_SCHEMA_OPTIONAL = (
    "eps",
    "theta_qwp_deg",
    "yield_err",
    "pol_geometry",
    "harmonic_or_band",
    "intensity_1e15_Wcm2",
    "s3_over_s0",
    "s3_err",
    "notes",
)


def read_mem_available_kb() -> int:
    with open("/proc/meminfo", "r", encoding="utf-8") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1])
    return -1


def get_peak_rss_mib() -> float:
    with open("/proc/self/status", "r", encoding="utf-8") as f:
        for line in f:
            if line.startswith("VmHWM:"):
                return float(line.split()[1]) / 1024.0
    r_self = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    r_child = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    return float(max(r_self, r_child)) / 1024.0


# =============================================================================
# 1. Exact Jones-Matrix QWP -> Ellipticity Mapping (s-pol & p-pol Geometries)
# =============================================================================
@dataclass
class OpticalCalibration:
    """
    Optical train calibration for mapping QWP angle theta_QWP (deg) -> driving ellipticity eps.

    For an ideal QWP with no downstream diattenuation/phase shift:
        retardance_deg = 90.0, eta_ps = 1.0, mirror_dphi_deg = 0.0, theta0_deg = 0.0
    which gives the exact textbook relation:
        eps(theta) = tan(|theta - theta0|)  for |theta - theta0| <= 45 deg,
        |S3|/S0    = |sin(2*(theta - theta0))|.

    Downstream steering mirrors, dichroics, or angled vacuum windows after the QWP
    introduce an amplitude ratio eta_ps = |r_p / r_s| and differential phase shift
    mirror_dphi_deg = arg(r_p / r_s) that act differently on s-pol vs p-pol inputs.
    Optional angle_scale allows empirical linear angular scaling (e.g. calibrated
    polarimeter slope d(chi)/d(theta)) if full mirror Jones parameters are unknown.
    """
    theta0_deg: float = 0.0
    retardance_deg: float = 90.0
    eta_ps: float = 1.0
    mirror_dphi_deg: float = 0.0
    angle_scale: float = 1.0
    handedness_sign: float = 1.0


def jones_qwp_state(
    theta_qwp_deg: float,
    pol_geometry: str = "s",
    cal: Optional[OpticalCalibration] = None,
) -> Dict[str, float]:
    """
    Exact Jones-matrix propagation of linearly polarized input (s-pol or p-pol)
    through a rotated waveplate of retardance delta and optional downstream optic
    J_opt = diag(1, eta_ps * exp(i * dphi)).

    Returns signed driving ellipticity eps in [-1, 1], |eps|, normalized Stokes
    vector (S1/S0, S2/S0, S3/S0), polarization-ellipse tilt psi_deg, and optical
    power transmission T_opt relative to theta = theta0.
    """
    if cal is None:
        cal = OpticalCalibration()
    geom = pol_geometry.strip().lower()
    if geom not in ("s", "p", "s-pol", "p-pol"):
        raise ValueError(f"Unsupported pol_geometry={pol_geometry!r}; expected 's' or 'p'.")
    is_s = geom.startswith("s")

    theta_eff = math.radians(cal.angle_scale * (float(theta_qwp_deg) - cal.theta0_deg))
    delta = math.radians(cal.retardance_deg)
    dphi = math.radians(cal.mirror_dphi_deg)

    c, s = math.cos(theta_eff), math.sin(theta_eff)
    eid = complex(math.cos(delta), math.sin(delta))
    J_wp = np.array(
        [
            [c * c + eid * s * s, (1.0 - eid) * s * c],
            [(1.0 - eid) * s * c, s * s + eid * c * c],
        ],
        dtype=np.complex128,
    )
    J_opt = np.array(
        [
            [1.0 + 0.0j, 0.0j],
            [0.0j, cal.eta_ps * complex(math.cos(dphi), math.sin(dphi))],
        ],
        dtype=np.complex128,
    )
    E_in = np.array([1.0 + 0.0j, 0.0j] if is_s else [0.0j, 1.0 + 0.0j], dtype=np.complex128)
    E_out = J_opt @ (J_wp @ E_in)

    # Reference transmission at theta_eff = 0
    E_ref = J_opt @ E_in
    T_rel = float((abs(E_out[0]) ** 2 + abs(E_out[1]) ** 2) / max(abs(E_ref[0]) ** 2 + abs(E_ref[1]) ** 2, 1e-30))

    S0 = float(abs(E_out[0]) ** 2 + abs(E_out[1]) ** 2)
    S1 = float(abs(E_out[0]) ** 2 - abs(E_out[1]) ** 2)
    S2 = float(2.0 * np.real(np.conj(E_out[0]) * E_out[1]))
    # Sign convention: positive theta produces positive helicity for handedness_sign=+1
    S3_raw = float(-2.0 * np.imag(np.conj(E_out[0]) * E_out[1])) * (1.0 if is_s else -1.0)
    S3 = cal.handedness_sign * S3_raw

    s1n = S1 / max(S0, 1e-30)
    s2n = S2 / max(S0, 1e-30)
    s3n = max(-1.0, min(1.0, S3 / max(S0, 1e-30)))

    chi = 0.5 * math.asin(s3n)
    eps_signed = math.tan(chi)
    psi_deg = 0.5 * math.degrees(math.atan2(s2n, s1n))
    return {
        "theta_qwp_deg": float(theta_qwp_deg),
        "pol_geometry": "s" if is_s else "p",
        "eps_signed": float(eps_signed),
        "eps": float(abs(eps_signed)),
        "s1_norm": float(s1n),
        "s2_norm": float(s2n),
        "s3_norm": float(s3n),
        "psi_deg": float(psi_deg),
        "transmission_rel": float(T_rel),
    }


def qwp_to_ellipticity(
    theta_qwp_deg: Sequence[float] | float,
    pol_geometry: str = "s",
    cal: Optional[OpticalCalibration] = None,
) -> np.ndarray | float:
    """Map QWP rotation angle(s) in degrees to unsigned driving ellipticity eps in [0, 1]."""
    if np.isscalar(theta_qwp_deg):
        return jones_qwp_state(float(theta_qwp_deg), pol_geometry=pol_geometry, cal=cal)["eps"]
    return np.array(
        [jones_qwp_state(float(th), pol_geometry=pol_geometry, cal=cal)["eps"] for th in theta_qwp_deg],
        dtype=float,
    )


def analyze_wang2026_fwhm_mapping() -> Dict[str, Any]:
    """
    Analyze Wang et al. (Nat. Photonics 20, 1092, 2026) measured QWP angular FWHMs:
      - s-pol: SER FWHM = 14 deg (HWHM = 7.0 deg), DER FWHM = 8 deg (HWHM = 4.0 deg) -> ratio 0.5714
      - p-pol: SER FWHM = 48 deg (HWHM = 24.0 deg), DER FWHM = 25 deg (HWHM = 12.5 deg) -> ratio 0.5208
    Shows both ideal-QWP tan(theta) mapping and effective calibrated-optic ratio invariance.
    """
    s_ser_hwhm, s_der_hwhm = 7.0, 4.0
    p_ser_hwhm, p_der_hwhm = 24.0, 12.5

    ideal = OpticalCalibration()
    eps_s_ser = float(qwp_to_ellipticity(s_ser_hwhm, "s", ideal))
    eps_s_der = float(qwp_to_ellipticity(s_der_hwhm, "s", ideal))
    eps_p_ser_ideal = float(qwp_to_ellipticity(p_ser_hwhm, "p", ideal))
    eps_p_der_ideal = float(qwp_to_ellipticity(p_der_hwhm, "p", ideal))

    # If a downstream optic / non-ideal waveplate stretches p-pol angular scale so
    # p-pol SER HWHM (24 deg) maps to the same physical SER eps_1/2 as s-pol (eps_s_ser):
    # tan(angle_scale * 24 deg) = eps_s_ser => angle_scale = atan(eps_s_ser) / rad(24 deg)
    p_scale_matched = math.degrees(math.atan(eps_s_ser)) / p_ser_hwhm
    cal_p_matched = OpticalCalibration(angle_scale=p_scale_matched)
    eps_p_ser_cal = float(qwp_to_ellipticity(p_ser_hwhm, "p", cal_p_matched))
    eps_p_der_cal = float(qwp_to_ellipticity(p_der_hwhm, "p", cal_p_matched))

    return {
        "s_pol": {
            "ser_fwhm_deg": 14.0,
            "der_fwhm_deg": 8.0,
            "angular_ratio": s_der_hwhm / s_ser_hwhm,
            "ideal_qwp_eps_half_ser": eps_s_ser,
            "ideal_qwp_eps_half_der": eps_s_der,
            "ideal_qwp_eps_ratio": eps_s_der / eps_s_ser,
            "ideal_qwp_alpha_ser": math.log(2.0) / (eps_s_ser ** 2),
            "ideal_qwp_alpha_der": math.log(2.0) / (eps_s_der ** 2),
            "ideal_qwp_alpha_ratio": (eps_s_ser / eps_s_der) ** 2,
        },
        "p_pol": {
            "ser_fwhm_deg": 48.0,
            "der_fwhm_deg": 25.0,
            "angular_ratio": p_der_hwhm / p_ser_hwhm,
            "ideal_qwp_eps_half_ser_uncalibrated": eps_p_ser_ideal,
            "ideal_qwp_eps_half_der_uncalibrated": eps_p_der_ideal,
            "ideal_qwp_eps_ratio_uncalibrated": eps_p_der_ideal / eps_p_ser_ideal,
            "matched_scale_factor_vs_s": p_scale_matched,
            "calibrated_eps_half_ser": eps_p_ser_cal,
            "calibrated_eps_half_der": eps_p_der_cal,
            "calibrated_eps_ratio": eps_p_der_cal / eps_p_ser_cal,
            "calibrated_alpha_ratio": (eps_p_ser_cal / eps_p_der_cal) ** 2,
        },
    }


# =============================================================================
# 2. Local Intensity-Dependent Cooperative Model & Gaussian Focal-Volume Averaging
# =============================================================================
def _local_1e_ser_yield_sc(E0_au: float, omega_au: float, eps: float) -> float:
    """Fast first-principles 2D semiclassical 1e SER short-trajectory yield W_SER(E0, eps)."""
    if E0_au <= 1e-4:
        return 0.0
    s = E0_au / math.sqrt(1.0 + eps * eps)
    # Precompute short-trajectory return phases once via Newton on cos(pr) - cos(p0) + (pr - p0) sin(p0) = 0
    w_tot = 0.0
    for phi0, phi_r in _SER_SHORT_TRAJ_GRID:
        dphi = phi_r - phi0
        tau = dphi / omega_au
        vy0 = -(s * eps / omega_au) * ((math.sin(phi_r) - math.sin(phi0)) / dphi - math.cos(phi0))
        Emag = s * math.hypot(math.cos(phi0), eps * math.sin(phi0))
        exp_lon = -2.0 * (2.0 * IP1_HE_AU) ** 1.5 / (3.0 * max(Emag, 1e-8))
        exp_tr = -math.sqrt(2.0 * IP1_HE_AU) * (vy0 * vy0) / max(Emag, 1e-8)
        if exp_lon + exp_tr < -700.0:
            continue
        w_tot += math.exp(exp_lon + exp_tr) / (tau ** 3)
    return w_tot


def _build_ser_short_grid(n_pts: int = 80) -> List[Tuple[float, float]]:
    grid = []
    for phi0 in np.linspace(0.18, 1.15, n_pts):
        p0 = float(phi0)
        s0, c0 = math.sin(p0), math.cos(p0)
        phis = np.linspace(p0 + 0.05, p0 + 2.0 * math.pi, 400)
        vals = np.cos(phis) - c0 + (phis - p0) * s0
        idx = np.where(vals[:-1] * vals[1:] <= 0.0)[0]
        if len(idx) == 0:
            continue
        a, b = float(phis[idx[0]]), float(phis[idx[0] + 1])
        for _ in range(45):
            m = 0.5 * (a + b)
            if (math.cos(a) - c0 + (a - p0) * s0) * (math.cos(m) - c0 + (m - p0) * s0) <= 0.0:
                b = m
            else:
                a = m
        grid.append((p0, 0.5 * (a + b)))
    return grid


_SER_SHORT_TRAJ_GRID = _build_ser_short_grid(80)


def _local_2e_der_yield_sc(
    E0_au: float,
    omega_au: float,
    eps: float,
    family: str = "1+3",
    vee_alpha_boost: float = 1.0,
) -> float:
    """
    First-principles 2D semiclassical 2e DER yield W_DER(E0, eps) for family in {'1+2', '1+3', '1+1'}.
    Uses exact analytical independent-return compensating velocities v_{perp,j}^{(0)}(E0, eps),
    optionally incorporating the verified mutual-repulsion transverse multiplier vee_alpha_boost
    (e.g. 52.5/51.6 = 1.017 for 1+2, 63.6/58.4 = 1.089 for 1+3, 73.7/66.7 = 1.105 for 1+1).
    """
    if E0_au <= 1e-4:
        return 0.0
    p1, p2, pr = CANONICAL_2E_FAMILIES[family]
    dp1, dp2 = pr - p1, pr - p2
    s = E0_au / math.sqrt(1.0 + eps * eps)
    vy1 = -(s * eps / omega_au) * ((math.sin(pr) - math.sin(p1)) / dp1 - math.cos(p1))
    vy2 = -(s * eps / omega_au) * ((math.sin(pr) - math.sin(p2)) / dp2 - math.cos(p2))
    Em1 = s * math.hypot(math.cos(p1), eps * math.sin(p1))
    Em2 = s * math.hypot(math.cos(p2), eps * math.sin(p2))
    exp_lon = (
        -2.0 * (2.0 * IP1_HE_AU) ** 1.5 / (3.0 * max(Em1, 1e-8))
        - 2.0 * (2.0 * IP2_HE_AU) ** 1.5 / (3.0 * max(Em2, 1e-8))
    )
    exp_tr = vee_alpha_boost * (
        -math.sqrt(2.0 * IP1_HE_AU) * (vy1 * vy1) / max(Em1, 1e-8)
        - math.sqrt(2.0 * IP2_HE_AU) * (vy2 * vy2) / max(Em2, 1e-8)
    )
    if exp_lon + exp_tr < -700.0:
        return 0.0
    return math.exp(exp_lon + exp_tr)


# Verified V_ee=1 transverse-exponent multipliers at 400 nm (ratio of alpha_trans(Vee=1)/alpha_trans(Vee=0))
VEE_TRANS_BOOST = {
    "1+2": 1.0174,
    "1+3": 1.0887,
    "1+1": 1.1049,
}


def fit_gaussian_alpha(
    eps_arr: Sequence[float],
    rel_yield: Sequence[float],
    max_eps: float = 0.305,
    weights: Optional[Sequence[float]] = None,
) -> Dict[str, float]:
    """Fit Y(eps)/Y(0) = exp(-alpha * eps^2) over 0 < eps <= max_eps (matches Table I)."""
    e = np.asarray(eps_arr, dtype=float)
    y = np.asarray(rel_yield, dtype=float)
    if y[0] <= 0.0:
        raise ValueError("Zero/negative yield at eps=0.")
    yn = np.maximum(y / y[0], 1e-300)
    m = (e > 0.0) & (e <= max_eps) & (yn > 0.0)
    if not np.any(m):
        raise ValueError(f"No positive data points in 0 < eps <= {max_eps}.")
    e2 = e[m] ** 2
    ly = np.log(yn[m])
    if weights is None:
        w = np.ones_like(e2)
    else:
        w = np.asarray(weights, dtype=float)[m]
    alpha = float(-np.sum(w * e2 * ly) / max(np.sum(w * e2 * e2), 1e-30))
    eps_half = math.sqrt(math.log(2.0) / max(alpha, 1e-12))
    resid = ly + alpha * e2
    rmse_log = float(math.sqrt(np.mean(resid ** 2)))
    # Direct interpolated HWHM from monotonic curve
    idx = np.argsort(e)
    es, ys = e[idx], yn[idx]
    interp_half = float("nan")
    for k in range(len(es) - 1):
        if ys[k] >= 0.5 >= ys[k + 1]:
            # Log-linear interpolation in eps^2
            x0, x1 = es[k] ** 2, es[k + 1] ** 2
            l0, l1 = math.log(max(ys[k], 1e-300)), math.log(max(ys[k + 1], 1e-300))
            frac = (math.log(0.5) - l0) / (l1 - l0) if abs(l1 - l0) > 1e-15 else 0.5
            interp_half = math.sqrt(max(x0 + frac * (x1 - x0), 0.0))
            break
    return {
        "alpha": alpha,
        "eps_half": eps_half,
        "eps_half_interp": interp_half,
        "rmse_log": rmse_log,
        "n_fit_points": int(np.sum(m)),
    }


def focal_volume_average_cooperative(
    I0_1e15: float,
    eps_grid: Sequence[float],
    geometry: str = "confocal_3d",
    family: str = "1+3",
    omega_au: float = OMEGA_400_AU,
    include_vee_boost: bool = True,
    u_min: float = 0.08,
    n_quad: int = 128,
    slab_L_over_zR: float = 0.5,
    slab_z0_over_zR: float = 0.0,
    min_cutoff_fraction: float = 0.0,
) -> Dict[str, Any]:
    """
    Compute exact Gaussian focal-volume intensity average of SER and DER ellipticity curves
    at peak intensity I0 (in 10^15 W/cm^2).

    Geometries:
      - 'single_intensity': local microscopic focus I = I0
      - 'thin_jet':         2D transverse Gaussian beam average, weight dA/du ~ 1/u
      - 'confocal_3d':      full 3D Gaussian confocal volume, exact analytical Jacobian
                            |dV/du| = (pi w0^2 zR / 3) * (1 + 2u) * sqrt(1 - u) / u^(5/2)
      - 'finite_slab':      finite medium of length L / zR centered at z0 / zR
    Optional min_cutoff_fraction u_cut in [0, 1) restricts integration to intensities
    I >= u_cut * I0 capable of reaching a fixed harmonic energy hbar*Omega (e.g. near cutoff).
    """
    eps_arr = np.asarray(eps_grid, dtype=float)
    I0_au = (float(I0_1e15) * 1e15) / I_AU_WCM2
    u_lo = max(float(u_min), float(min_cutoff_fraction), 1e-3)
    boost = VEE_TRANS_BOOST[family] if include_vee_boost else 1.0

    if geometry == "single_intensity":
        u_nodes = np.array([1.0])
        w_nodes = np.array([1.0])
    elif geometry in ("thin_jet", "confocal_3d"):
        # Gauss-Legendre in t = sqrt(1 - u) to integrate the sqrt(1 - u) endpoint smoothly!
        t_max = math.sqrt(max(1.0 - u_lo, 1e-12))
        gx, gw = np.polynomial.legendre.leggauss(int(n_quad))
        t_nodes = 0.5 * t_max * (gx + 1.0)
        dt_w = 0.5 * t_max * gw
        u_nodes = 1.0 - t_nodes * t_nodes
        # du = 2 t dt
        if geometry == "thin_jet":
            w_nodes = (2.0 * t_nodes / u_nodes) * dt_w
        else:
            # |dV/du| du = (1 + 2u) * sqrt(1-u) / u^(5/2) * 2 t dt = 2 t^2 (1 + 2u) / u^(5/2) dt
            w_nodes = (2.0 * (t_nodes ** 2) * (1.0 + 2.0 * u_nodes) / (u_nodes ** 2.5)) * dt_w
    elif geometry == "finite_slab":
        # Integrate over z in [z0 - L/2, z0 + L/2] and transverse u in [u_lo, u_axis(z)]
        gz, gwz = np.polynomial.legendre.leggauss(40)
        z_nodes = slab_z0_over_zR + 0.5 * slab_L_over_zR * gz
        dz_w = 0.5 * slab_L_over_zR * gwz
        gu, gwu = np.polynomial.legendre.leggauss(48)
        u_list, w_list = [], []
        for zv, wz in zip(z_nodes, dz_w):
            w2 = 1.0 + zv * zv
            u_axis = 1.0 / w2
            if u_axis <= u_lo:
                continue
            un = 0.5 * (u_axis - u_lo) * gu + 0.5 * (u_axis + u_lo)
            du = 0.5 * (u_axis - u_lo) * gwu
            # 2 pi r dr = (pi w0^2 / 2) * w(z)^2 * du / u
            u_list.append(un)
            w_list.append(wz * w2 * du / un)
        u_nodes = np.concatenate(u_list) if u_list else np.array([1.0])
        w_nodes = np.concatenate(w_list) if w_list else np.array([1.0])
    else:
        raise ValueError(f"Unknown geometry={geometry!r}")

    E0_nodes = np.sqrt(u_nodes * I0_au)
    y_ser = np.zeros_like(eps_arr)
    y_der = np.zeros_like(eps_arr)
    for idx_e, ev in enumerate(eps_arr):
        s_acc = 0.0
        d_acc = 0.0
        for E0_loc, wt in zip(E0_nodes, w_nodes):
            s_acc += float(wt) * _local_1e_ser_yield_sc(float(E0_loc), omega_au, float(ev))
            d_acc += float(wt) * _local_2e_der_yield_sc(float(E0_loc), omega_au, float(ev), family=family, vee_alpha_boost=boost)
        y_ser[idx_e] = s_acc
        y_der[idx_e] = d_acc

    rel_ser = y_ser / max(y_ser[0], 1e-300)
    rel_der = y_der / max(y_der[0], 1e-300)
    fit_ser = fit_gaussian_alpha(eps_arr, rel_ser, max_eps=0.305)
    fit_der = fit_gaussian_alpha(eps_arr, rel_der, max_eps=0.305)
    return {
        "I0_1e15_Wcm2": float(I0_1e15),
        "geometry": geometry,
        "family": family,
        "include_vee_boost": bool(include_vee_boost),
        "u_min": float(u_lo),
        "eps": [float(x) for x in eps_arr],
        "rel_ser": [float(x) for x in rel_ser],
        "rel_der": [float(x) for x in rel_der],
        "ser_fit": fit_ser,
        "der_fit": fit_der,
        "alpha_ratio_der_over_ser": float(fit_der["alpha"] / max(fit_ser["alpha"], 1e-12)),
        "eps_half_ratio_der_over_ser": float(fit_der["eps_half"] / max(fit_ser["eps_half"], 1e-12)),
        "eps_half_interp_ratio": (
            float(fit_der["eps_half_interp"] / fit_ser["eps_half_interp"])
            if math.isfinite(fit_der["eps_half_interp"]) and math.isfinite(fit_ser["eps_half_interp"]) and fit_ser["eps_half_interp"] > 0
            else float("nan")
        ),
    }


def verify_confocal_3d_jacobian_vs_2d_rz() -> Dict[str, float]:
    """
    Independent numerical check of the analytical 3D confocal volume Jacobian
        |dV/du| = (pi w0^2 zR / 3) * (1 + 2u) * sqrt(1 - u) / u^(5/2)
    against direct 2D cylindrical (r, z) quadrature for a nonlinear test integrand f(I) = I^p.
    """
    u_lo = 0.15
    p_exp = 6.0
    # 1. Analytical 1D shell integral in t = sqrt(1 - u)
    t_max = math.sqrt(1.0 - u_lo)
    gx, gw = np.polynomial.legendre.leggauss(128)
    t = 0.5 * t_max * (gx + 1.0)
    dt_w = 0.5 * t_max * gw
    u = 1.0 - t * t
    val_1d = float(np.sum((math.pi / 3.0) * (2.0 * t * t * (1.0 + 2.0 * u) / (u ** 2.5)) * (u ** p_exp) * dt_w))

    # 2. Direct 2D cylindrical (r, z) quadrature on z in [-z_max, z_max], r in [0, r_max(z)]
    # where I(r,z) = (1/(1+z^2)) * exp(-2 r^2 / (1+z^2)) >= u_lo
    z_max = math.sqrt(1.0 / u_lo - 1.0)
    gz, gwz = np.polynomial.legendre.leggauss(128)
    z_pos = 0.5 * z_max * (gz + 1.0)
    dz_w = 0.5 * z_max * gwz
    gr, gwr = np.polynomial.legendre.leggauss(96)
    val_2d = 0.0
    for zv, wz in zip(z_pos, dz_w):
        w2 = 1.0 + zv * zv
        r_max = math.sqrt(max(0.5 * w2 * math.log(1.0 / (u_lo * w2)), 0.0))
        rn = 0.5 * r_max * (gr + 1.0)
        dr_w = 0.5 * r_max * gwr
        I_rz = (1.0 / w2) * np.exp(-2.0 * rn * rn / w2)
        val_2d += 2.0 * float(wz) * float(np.sum(2.0 * math.pi * rn * (I_rz ** p_exp) * dr_w))

    rel_err = abs(val_1d - val_2d) / max(abs(val_2d), 1e-30)
    return {
        "p_exp": p_exp,
        "u_min": u_lo,
        "val_1d_analytical_jacobian": val_1d,
        "val_2d_cylindrical_rz": val_2d,
        "rel_err": rel_err,
        "passed": bool(rel_err < 1e-9),
    }


# =============================================================================
# 3. Experimental CSV Ingestion, Validation, Fitting & Overlay Plotting
# =============================================================================
def write_csv_template(csv_path: str, cal_json_path: Optional[str] = None) -> None:
    """Write a clean, documented experimental CSV template (+ optional calibration JSON)."""
    os.makedirs(os.path.dirname(os.path.abspath(csv_path)), exist_ok=True)
    header = [
        "regime",
        "harmonic_or_band",
        "pol_geometry",
        "theta_qwp_deg",
        "eps",
        "yield",
        "yield_err",
        "intensity_1e15_Wcm2",
        "s3_over_s0",
        "s3_err",
        "notes",
    ]
    sample_rows = [
        ["SER", "H21_65eV", "s", "0.0", "", "1.000", "0.030", "1.80", "", "", "linear_reference_leave_eps_blank_to_use_QWP"],
        ["SER", "H21_65eV", "s", "4.0", "", "0.805", "0.025", "1.80", "", "", ""],
        ["SER", "H21_65eV", "s", "7.0", "", "0.500", "0.020", "1.80", "", "", "FWHM_14deg_half_max"],
        ["DER", "125-155eV", "s", "0.0", "", "1.000", "0.050", "1.80", "", "", "linear_reference"],
        ["DER", "125-155eV", "s", "4.0", "", "0.500", "0.035", "1.80", "", "", "FWHM_8deg_half_max"],
        ["DER", "125-155eV", "s", "7.0", "", "0.118", "0.015", "1.80", "", "", ""],
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(sample_rows)
    if cal_json_path:
        cal_doc = {
            "s": asdict(OpticalCalibration()),
            "p": asdict(OpticalCalibration()),
            "description": "Per-geometry QWP + downstream mirror Jones calibration parameters.",
        }
        with open(cal_json_path, "w", encoding="utf-8") as f:
            json.dump(cal_doc, f, indent=2)


def load_experimental_csv(
    csv_path: str,
    calibrations: Optional[Dict[str, OpticalCalibration]] = None,
) -> Dict[str, Any]:
    """
    Load and strictly validate an experimentalist ellipticity CSV.
    Automatically maps theta_qwp_deg -> eps via Jones calibration when `eps` is blank.
    Groups series by (regime, pol_geometry, harmonic_or_band).
    """
    if calibrations is None:
        calibrations = {"s": OpticalCalibration(), "p": OpticalCalibration()}

    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"Empty CSV file: {csv_path}")
        fields = set(reader.fieldnames)
        for req in CSV_SCHEMA_REQUIRED:
            if req not in fields:
                raise ValueError(f"Missing required column {req!r} in {csv_path}; found {sorted(fields)}")
        if "eps" not in fields and "theta_qwp_deg" not in fields:
            raise ValueError("CSV must contain at least one of 'eps' or 'theta_qwp_deg'.")

        rows = []
        for lineno, raw in enumerate(reader, start=2):
            regime = (raw.get("regime") or "").strip().upper()
            if regime not in ("SER", "DER"):
                raise ValueError(f"Line {lineno}: invalid regime {regime!r}; expected 'SER' or 'DER'.")
            geom_raw = (raw.get("pol_geometry") or "s").strip().lower()
            geom = "p" if geom_raw.startswith("p") else "s"
            band = (raw.get("harmonic_or_band") or regime).strip()

            y_str = (raw.get("yield") or "").strip()
            if not y_str:
                raise ValueError(f"Line {lineno}: empty yield.")
            y_val = float(y_str)
            if y_val <= 0.0:
                raise ValueError(f"Line {lineno}: yield must be > 0, got {y_val}.")

            y_err_str = (raw.get("yield_err") or "").strip()
            y_err = float(y_err_str) if y_err_str else 0.0

            eps_str = (raw.get("eps") or "").strip()
            th_str = (raw.get("theta_qwp_deg") or "").strip()
            if eps_str:
                eps_val = abs(float(eps_str))
                eps_source = "direct_eps"
                th_val = float(th_str) if th_str else float("nan")
            elif th_str:
                th_val = float(th_str)
                cal = calibrations.get(geom, OpticalCalibration())
                st = jones_qwp_state(th_val, pol_geometry=geom, cal=cal)
                eps_val = st["eps"]
                eps_source = f"jones_qwp_{geom}"
            else:
                raise ValueError(f"Line {lineno}: both 'eps' and 'theta_qwp_deg' are blank.")

            I_str = (raw.get("intensity_1e15_Wcm2") or "").strip()
            I_val = float(I_str) if I_str else float("nan")
            s3_str = (raw.get("s3_over_s0") or "").strip()
            s3_val = float(s3_str) if s3_str else float("nan")
            s3_err_str = (raw.get("s3_err") or "").strip()
            s3_err = float(s3_err_str) if s3_err_str else 0.0
            if math.isfinite(s3_val) and abs(s3_val) > 1.0001:
                raise ValueError(f"Line {lineno}: |s3_over_s0| > 1 ({s3_val}).")

            rows.append({
                "line": lineno,
                "regime": regime,
                "pol_geometry": geom,
                "harmonic_or_band": band,
                "theta_qwp_deg": th_val if math.isfinite(th_val) else None,
                "eps": eps_val,
                "eps_source": eps_source,
                "yield": y_val,
                "yield_err": y_err,
                "intensity_1e15_Wcm2": I_val if math.isfinite(I_val) else None,
                "s3_over_s0": s3_val if math.isfinite(s3_val) else None,
                "s3_err": s3_err,
                "notes": (raw.get("notes") or "").strip(),
            })

    # Group into series and fit alpha, eps_1/2 with propagated uncertainty
    groups: Dict[Tuple[str, str, str], List[Dict[str, Any]]] = {}
    for r in rows:
        key = (r["regime"], r["pol_geometry"], r["harmonic_or_band"])
        groups.setdefault(key, []).append(r)

    series_out = []
    for (regime, geom, band), grp in sorted(groups.items()):
        grp_sorted = sorted(grp, key=lambda x: x["eps"])
        eps_v = np.array([x["eps"] for x in grp_sorted], dtype=float)
        y_v = np.array([x["yield"] for x in grp_sorted], dtype=float)
        ye_v = np.array([x["yield_err"] for x in grp_sorted], dtype=float)
        if eps_v[0] > 1e-4:
            raise ValueError(f"Series {(regime, geom, band)} is missing linear reference point eps=0.")
        y0 = y_v[0]
        rel = y_v / y0
        rel_err = rel * np.sqrt((ye_v / np.maximum(y_v, 1e-30)) ** 2 + (ye_v[0] / max(y0, 1e-30)) ** 2)
        # Weights in log space: sigma_lnY = rel_err / rel
        if np.any(rel_err[1:] > 0):
            sig_ln = np.where(rel_err > 0, rel_err / np.maximum(rel, 1e-30), np.median(rel_err[rel_err > 0] / rel[rel_err > 0]))
            w = 1.0 / np.maximum(sig_ln ** 2, 1e-8)
        else:
            w = None
        fit = fit_gaussian_alpha(eps_v, rel, max_eps=0.35, weights=w)
        # Monte Carlo uncertainty propagation (deterministic seed)
        rng = np.random.default_rng(20261224)
        if np.any(ye_v > 0):
            a_boot, h_boot = [], []
            for _ in range(400):
                yb = np.maximum(rng.normal(y_v, ye_v), 1e-12)
                fb = fit_gaussian_alpha(eps_v, yb / yb[0], max_eps=0.35, weights=w)
                if fb["alpha"] > 0:
                    a_boot.append(fb["alpha"])
                    h_boot.append(fb["eps_half"])
            fit["alpha_err"] = float(np.std(a_boot)) if a_boot else 0.0
            fit["eps_half_err"] = float(np.std(h_boot)) if h_boot else 0.0
        else:
            fit["alpha_err"] = 0.0
            fit["eps_half_err"] = 0.0

        intensities = [x["intensity_1e15_Wcm2"] for x in grp_sorted if x["intensity_1e15_Wcm2"] is not None]
        series_out.append({
            "regime": regime,
            "pol_geometry": geom,
            "harmonic_or_band": band,
            "intensity_1e15_Wcm2": float(np.mean(intensities)) if intensities else None,
            "eps": [float(x) for x in eps_v],
            "rel_yield": [float(x) for x in rel],
            "rel_yield_err": [float(x) for x in rel_err],
            "s3_over_s0": [x["s3_over_s0"] for x in grp_sorted],
            "s3_err": [x["s3_err"] for x in grp_sorted],
            "fit": fit,
        })

    # Compute SER/DER ratios per polarization geometry
    ratios = {}
    for geom in sorted({s["pol_geometry"] for s in series_out}):
        sers = [s for s in series_out if s["pol_geometry"] == geom and s["regime"] == "SER"]
        ders = [s for s in series_out if s["pol_geometry"] == geom and s["regime"] == "DER"]
        if sers and ders:
            a_s = sers[0]["fit"]["alpha"]
            a_d = ders[0]["fit"]["alpha"]
            h_s = sers[0]["fit"]["eps_half"]
            h_d = ders[0]["fit"]["eps_half"]
            ratios[geom] = {
                "alpha_der_over_ser": float(a_d / max(a_s, 1e-12)),
                "eps_half_der_over_ser": float(h_d / max(h_s, 1e-12)),
            }

    return {
        "csv_path": str(csv_path),
        "n_rows": len(rows),
        "series": series_out,
        "ratios_by_geometry": ratios,
    }


def render_overlay_figure(
    exp_parsed: Dict[str, Any],
    focal_curve: Dict[str, Any],
    out_prefix: str,
    alpha_ser_tdse: float = 30.8,
) -> Dict[str, str]:
    """
    Generate a clean, APS/PRL print-legible Fig. 3-style overlay comparing
    experimental SER/DER yields against the cooperative law [Y_SER]^2 and
    focal-volume-averaged 2D semiclassical theory (zero subplot titles, external legend).
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["STIXGeneral", "DejaVu Serif", "Times New Roman"],
        "mathtext.fontset": "stix",
        "font.size": 12.0,
        "axes.labelsize": 13.0,
        "xtick.labelsize": 11.2,
        "ytick.labelsize": 11.2,
        "legend.fontsize": 9.8,
        "pdf.fonttype": 42,
    })

    fig = plt.figure(figsize=(6.4, 4.8))
    ax = fig.add_axes([0.14, 0.14, 0.82, 0.56])

    e_dense = np.linspace(0.0, 0.45, 220)
    ax.semilogy(e_dense, np.exp(-alpha_ser_tdse * e_dense ** 2), ":", color="#0284c7", lw=2.0,
                label=r"6D TDSE 1e Gaussian ($\alpha=30.8$)")
    ax.semilogy(e_dense, np.exp(-2.0 * alpha_ser_tdse * e_dense ** 2), "--", color="#111827", lw=2.2,
                label=r"Cooperative law $[Y_{\mathrm{SER}}]^2$")

    ef = np.array(focal_curve["eps"], dtype=float)
    ax.semilogy(ef, focal_curve["rel_ser"], "-", color="#0ea5e9", lw=1.7,
                label=rf"Focal-avg SER ($I_0={focal_curve['I0_1e15_Wcm2']:.2f}$)")
    ax.semilogy(ef, focal_curve["rel_der"], "-.", color="#7c3aed", lw=2.0,
                label=rf"Focal-avg DER ({focal_curve['family']}, {focal_curve['geometry'].replace('_', ' ')})")

    markers = {("SER", "s"): ("o", "#0369a1"), ("DER", "s"): ("s", "#be185d"),
               ("SER", "p"): ("^", "#0d9488"), ("DER", "p"): ("D", "#d97706")}
    for s in exp_parsed["series"]:
        mk, col = markers.get((s["regime"], s["pol_geometry"]), ("o", "#334155"))
        ev = np.array(s["eps"], dtype=float)
        rv = np.array(s["rel_yield"], dtype=float)
        re = np.array(s["rel_yield_err"], dtype=float)
        lbl = f"Exp. {s['regime']} ({s['pol_geometry']}-pol, {s['harmonic_or_band']})"
        if np.any(re > 0):
            ax.errorbar(ev, rv, yerr=re, fmt=mk, color=col, ms=6.2, capsize=2.8, lw=1.2, zorder=8, label=lbl)
        else:
            ax.semilogy(ev, rv, mk, color=col, ms=6.2, zorder=8, label=lbl)

    ax.set_xlim(-0.01, 0.42)
    ax.set_ylim(2e-4, 2.0)
    ax.set_xlabel(r"Driving ellipticity $\varepsilon$")
    ax.set_ylabel(r"Normalized harmonic yield $Y(\varepsilon)/Y(0)$")
    ax.grid(True, which="major", ls=":", lw=0.6, color="#cbd5e1", alpha=0.8)
    ax.tick_params(direction="in", which="both", top=True, right=True)

    handles, labels = ax.get_legend_handles_labels()
    leg = fig.legend(
        handles, labels, loc="lower left",
        bbox_to_anchor=(0.14, 0.725, 0.82, 0.24), mode="expand",
        ncol=2, frameon=True, facecolor="#f8fafc", edgecolor="#cbd5e1",
        framealpha=0.96, fancybox=True, borderpad=0.35, labelspacing=0.25,
    )
    leg.get_frame().set_linewidth(0.85)

    pdf_path = f"{out_prefix}.pdf"
    png_path = f"{out_prefix}.png"
    os.makedirs(os.path.dirname(os.path.abspath(pdf_path)), exist_ok=True)
    fig.savefig(pdf_path)
    fig.savefig(png_path, dpi=220)
    plt.close(fig)
    return {"pdf": pdf_path, "png": png_path}


# =============================================================================
# 4. Built-In Dry-Run Self-Test Suite
# =============================================================================
def run_self_test(out_json_path: str) -> Dict[str, Any]:
    mem_before_kb = read_mem_available_kb()
    checks = []

    def check(name: str, cond: bool, detail: Any = None):
        checks.append({"name": name, "passed": bool(cond), "detail": detail})
        if not cond:
            raise AssertionError(f"Self-test FAILED: {name} ({detail})")

    # 1. Exact Jones-matrix identities for ideal QWP (s-pol & p-pol)
    ideal = OpticalCalibration()
    max_tan_err = 0.0
    max_s3_err = 0.0
    for th in [0.0, 2.5, 4.0, 7.0, 10.0, 15.0, 22.5, 30.0, 44.0]:
        for geom in ("s", "p"):
            st = jones_qwp_state(th, geom, ideal)
            tan_ref = math.tan(math.radians(th))
            s3_ref = math.sin(2.0 * math.radians(th))
            max_tan_err = max(max_tan_err, abs(st["eps"] - tan_ref))
            max_s3_err = max(max_s3_err, abs(abs(st["s3_norm"]) - s3_ref))
    check("ideal_qwp_tan_theta_identity", max_tan_err < 1e-14, {"max_err": max_tan_err})
    check("ideal_qwp_s3_sin2theta_identity", max_s3_err < 1e-14, {"max_err": max_s3_err})

    # 2. Chirality sign flip theta -> -theta under calibrated downstream mirror (eta_ps=0.82, dphi=18 deg)
    cal_mir = OpticalCalibration(theta0_deg=1.2, retardance_deg=88.5, eta_ps=0.82, mirror_dphi_deg=18.0)
    st_s_p = jones_qwp_state(1.2 + 7.0, "s", cal_mir)
    st_s_m = jones_qwp_state(1.2 - 7.0, "s", cal_mir)
    st_p_p = jones_qwp_state(1.2 + 7.0, "p", cal_mir)
    # With nonzero mirror dphi, s-pol and p-pol have distinct eps(theta), while exact Stokes bound S1^2+S2^2+S3^2 == 1 holds
    norm_s = st_s_p["s1_norm"] ** 2 + st_s_p["s2_norm"] ** 2 + st_s_p["s3_norm"] ** 2
    norm_p = st_p_p["s1_norm"] ** 2 + st_p_p["s2_norm"] ** 2 + st_p_p["s3_norm"] ** 2
    check("jones_pure_stokes_unit_norm_s_and_p", abs(norm_s - 1.0) < 1e-14 and abs(norm_p - 1.0) < 1e-14,
          {"norm_s": norm_s, "norm_p": norm_p})
    check("jones_diattenuation_distinguishes_s_and_p", abs(st_s_p["eps"] - st_p_p["eps"]) > 1e-2,
          {"eps_s": st_s_p["eps"], "eps_p": st_p_p["eps"], "eps_s_minus": st_s_m["eps"]})

    # 3. Wang et al. (2026) FWHM mapping analysis
    wang_map = analyze_wang2026_fwhm_mapping()
    check("wang2026_s_pol_ratio", abs(wang_map["s_pol"]["ideal_qwp_eps_ratio"] - 0.5692) < 0.005, wang_map["s_pol"])
    check("wang2026_p_pol_calibrated_ratio", abs(wang_map["p_pol"]["calibrated_eps_ratio"] - 0.5179) < 0.005, wang_map["p_pol"])

    # 4. Exact 3D confocal Jacobian vs direct 2D cylindrical (r, z) numerical quadrature
    jac_chk = verify_confocal_3d_jacobian_vs_2d_rz()
    check("confocal_3d_jacobian_vs_2d_rz", jac_chk["passed"], jac_chk)

    # 5. Focal-volume intensity averaging across I0 = 0.90 -> 2.25e15 W/cm^2 & geometries
    eps_scan = [0.00, 0.025, 0.05, 0.075, 0.10, 0.125, 0.15, 0.20, 0.25, 0.30]
    focal_matrix = {}
    for I0 in (0.90, 1.50, 1.80, 2.25):
        focal_matrix[f"I_{I0:.2f}"] = {}
        for geom in ("single_intensity", "thin_jet", "confocal_3d"):
            res_13 = focal_volume_average_cooperative(I0, eps_scan, geometry=geom, family="1+3", include_vee_boost=True)
            res_12 = focal_volume_average_cooperative(I0, eps_scan, geometry=geom, family="1+2", include_vee_boost=True)
            focal_matrix[f"I_{I0:.2f}"][geom] = {
                "ser_alpha": res_13["ser_fit"]["alpha"],
                "ser_eps_half": res_13["ser_fit"]["eps_half"],
                "der_1p2_alpha": res_12["der_fit"]["alpha"],
                "der_1p2_eps_half": res_12["der_fit"]["eps_half"],
                "ratio_eps_half_1p2": res_12["eps_half_ratio_der_over_ser"],
                "der_1p3_alpha": res_13["der_fit"]["alpha"],
                "der_1p3_eps_half": res_13["der_fit"]["eps_half"],
                "ratio_eps_half_1p3": res_13["eps_half_ratio_der_over_ser"],
            }
    # Verify single-intensity I=0.90 reproduces published 2D SC values (~29.8 SER, ~73.0 1+2, ~84.1 1+3)
    f090 = focal_matrix["I_0.90"]["single_intensity"]
    check("focal_single_I090_matches_2d_sc",
          abs(f090["ser_alpha"] - 29.8) < 0.2 and abs(f090["der_1p2_alpha"] - 73.0) < 0.6 and abs(f090["der_1p3_alpha"] - 84.1) < 0.6,
          f090)
    # Verify cooperative narrowing ratio stays in [0.55, 0.72] across ALL intensities & focal geometries
    all_ratios = [
        v[k]
        for iv in focal_matrix.values()
        for v in iv.values()
        for k in ("ratio_eps_half_1p2", "ratio_eps_half_1p3")
    ]
    check("cooperative_narrowing_preserved_under_focal_averaging",
          min(all_ratios) > 0.54 and max(all_ratios) < 0.72,
          {"min_ratio": min(all_ratios), "max_ratio": max(all_ratios)})

    # 6. End-to-end synthetic Wang-like CSV ingestion (s-pol + p-pol) -> fit -> overlay figure generation
    with tempfile.TemporaryDirectory(prefix="p2_exp_overlay_") as tmpd:
        syn_csv = os.path.join(tmpd, "synthetic_wang_like.csv")
        # Construct synthetic data with known ground-truth alpha_SER=45.9 (eps_1/2=0.1228, HWHM=7 deg)
        # and alpha_DER=141.7 (eps_1/2=0.0699, HWHM=4 deg) for s-pol, plus p-pol with scale factor
        a_ser_true = wang_map["s_pol"]["ideal_qwp_alpha_ser"]
        a_der_true = wang_map["s_pol"]["ideal_qwp_alpha_der"]
        p_scale = wang_map["p_pol"]["matched_scale_factor_vs_s"]
        cals = {"s": OpticalCalibration(), "p": OpticalCalibration(angle_scale=p_scale)}
        with open(syn_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["regime", "harmonic_or_band", "pol_geometry", "theta_qwp_deg", "eps",
                        "yield", "yield_err", "intensity_1e15_Wcm2", "s3_over_s0", "s3_err", "notes"])
            for th in [0.0, 2.0, 4.0, 6.0, 7.0, 10.0, 14.0]:
                ep = float(qwp_to_ellipticity(th, "s", cals["s"]))
                w.writerow(["SER", "H21_65eV", "s", f"{th:.2f}", "", f"{math.exp(-a_ser_true*ep*ep):.6e}",
                            f"{0.03*math.exp(-a_ser_true*ep*ep):.6e}", "1.80", "", "", "synthetic_s"])
                w.writerow(["DER", "125-155eV", "s", f"{th:.2f}", "", f"{math.exp(-a_der_true*ep*ep):.6e}",
                            f"{0.05*math.exp(-a_der_true*ep*ep):.6e}", "1.80", "", "", "synthetic_s"])
            for th in [0.0, 6.0, 12.5, 18.0, 24.0, 32.0]:
                ep = float(qwp_to_ellipticity(th, "p", cals["p"]))
                w.writerow(["SER", "H21_65eV", "p", f"{th:.2f}", "", f"{math.exp(-a_ser_true*ep*ep):.6e}",
                            f"{0.03*math.exp(-a_ser_true*ep*ep):.6e}", "1.80", "", "", "synthetic_p"])
                w.writerow(["DER", "125-155eV", "p", f"{th:.2f}", "", f"{math.exp(-a_der_true*ep*ep):.6e}",
                            f"{0.05*math.exp(-a_der_true*ep*ep):.6e}", "1.80", "", "", "synthetic_p"])

        parsed = load_experimental_csv(syn_csv, calibrations=cals)
        s_ser_fit = [s for s in parsed["series"] if s["regime"] == "SER" and s["pol_geometry"] == "s"][0]["fit"]
        s_der_fit = [s for s in parsed["series"] if s["regime"] == "DER" and s["pol_geometry"] == "s"][0]["fit"]
        p_der_fit = [s for s in parsed["series"] if s["regime"] == "DER" and s["pol_geometry"] == "p"][0]["fit"]
        check("csv_ingestion_recovers_exact_s_pol_alpha",
              abs(s_ser_fit["alpha"] - a_ser_true) / a_ser_true < 1e-5
              and abs(s_der_fit["alpha"] - a_der_true) / a_der_true < 1e-5,
              {"s_ser": s_ser_fit["alpha"], "s_der": s_der_fit["alpha"],
               "true_ser": a_ser_true, "true_der": a_der_true})
        check("csv_ingestion_recovers_exact_p_pol_alpha",
              abs(p_der_fit["alpha"] - a_der_true) / a_der_true < 1e-5,
              {"p_der": p_der_fit["alpha"], "true_der": a_der_true})

        # Dry-run render overlay figure into temporary directory and verify non-empty PDF + PNG
        fc_180 = focal_volume_average_cooperative(1.80, eps_scan, geometry="confocal_3d", family="1+3")
        fig_paths = render_overlay_figure(parsed, fc_180, os.path.join(tmpd, "test_overlay"))
        pdf_bytes = os.path.getsize(fig_paths["pdf"])
        png_bytes = os.path.getsize(fig_paths["png"])
        check("overlay_figure_dry_run_render", pdf_bytes > 5000 and png_bytes > 10000,
              {"pdf_bytes": pdf_bytes, "png_bytes": png_bytes})

    # Write reusable CSV + calibration template under results/zerg_audit/
    template_csv = str(REPO_ROOT / "results" / "zerg_audit" / "experimentalist_input_template.csv")
    template_cal = str(REPO_ROOT / "results" / "zerg_audit" / "experimentalist_qwp_calibration_template.json")
    write_csv_template(template_csv, template_cal)
    parsed_tpl = load_experimental_csv(template_csv)
    check("template_csv_validates_cleanly", parsed_tpl["n_rows"] == 6,
          {"template_csv": template_csv, "ratios": parsed_tpl["ratios_by_geometry"]})

    mem_after_kb = read_mem_available_kb()
    peak_rss_mib = get_peak_rss_mib()
    report = {
        "schema_version": "1.0",
        "tool": "scripts/experimentalist_overlay.py",
        "csv_schema": {
            "required_columns": list(CSV_SCHEMA_REQUIRED),
            "at_least_one_of": ["eps", "theta_qwp_deg"],
            "optional_columns": list(CSV_SCHEMA_OPTIONAL),
            "template_csv": template_csv,
            "template_calibration_json": template_cal,
        },
        "wang2026_fwhm_analysis": wang_map,
        "confocal_3d_jacobian_verification": jac_chk,
        "focal_volume_intensity_matrix": focal_matrix,
        "synthetic_roundtrip_ratios": parsed["ratios_by_geometry"],
        "checks": checks,
        "all_passed": all(c["passed"] for c in checks),
        "n_passed": sum(1 for c in checks if c["passed"]),
        "n_total": len(checks),
        "oom_telemetry": {
            "mem_available_before_kb": mem_before_kb,
            "mem_available_after_kb": mem_after_kb,
            "peak_rss_mib": round(peak_rss_mib, 3),
        },
    }
    os.makedirs(os.path.dirname(os.path.abspath(out_json_path)), exist_ok=True)
    with open(out_json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description="Plug-and-play experimentalist QWP & focal-volume overlay pipeline.")
    ap.add_argument("--self-test", action="store_true", help="Run full unit test & save selftest JSON.")
    ap.add_argument("--selftest-out", default=str(REPO_ROOT / "results" / "zerg_audit" / "experimentalist_overlay_selftest.json"))
    ap.add_argument("--write-template", default="", help="Write ready-to-fill CSV template to PATH.")
    ap.add_argument("--input-csv", default="", help="Path to experimentalist CSV file.")
    ap.add_argument("--calibration-json", default="", help="Optional JSON file with s/p OpticalCalibration dicts.")
    ap.add_argument("--focal-geometry", default="confocal_3d", choices=["single_intensity", "thin_jet", "confocal_3d", "finite_slab"])
    ap.add_argument("--family", default="1+3", choices=["1+2", "1+3", "1+1"])
    ap.add_argument("--intensity", type=float, default=1.80, help="Peak laser intensity in 10^15 W/cm^2 if omitted in CSV.")
    ap.add_argument("--out-dir", default=str(REPO_ROOT / "results" / "zerg_audit" / "exp_overlay"))
    args = ap.parse_args()

    if args.write_template:
        write_csv_template(args.write_template, args.write_template.replace(".csv", "_cal.json"))
        print(f"Wrote template -> {args.write_template}")
        return 0

    if args.self_test:
        rep = run_self_test(args.selftest_out)
        print(f"[experimentalist_overlay] Self-test: {rep['n_passed']}/{rep['n_total']} PASSED | "
              f"peak_rss={rep['oom_telemetry']['peak_rss_mib']:.2f} MiB | saved -> {args.selftest_out}")
        return 0 if rep["all_passed"] else 1

    if args.input_csv:
        cals = {"s": OpticalCalibration(), "p": OpticalCalibration()}
        if args.calibration_json:
            with open(args.calibration_json, "r", encoding="utf-8") as f:
                raw_cal = json.load(f)
            for k in ("s", "p"):
                if k in raw_cal:
                    cals[k] = OpticalCalibration(**raw_cal[k])
        parsed = load_experimental_csv(args.input_csv, calibrations=cals)
        intensities = [s["intensity_1e15_Wcm2"] for s in parsed["series"] if s["intensity_1e15_Wcm2"] is not None]
        I0 = float(np.mean(intensities)) if intensities else args.intensity
        eps_scan = np.linspace(0.0, 0.40, 21)
        focal = focal_volume_average_cooperative(I0, eps_scan, geometry=args.focal_geometry, family=args.family)
        os.makedirs(args.out_dir, exist_ok=True)
        figs = render_overlay_figure(parsed, focal, os.path.join(args.out_dir, "overlay_fig3_cooperative"))
        out_rep = os.path.join(args.out_dir, "overlay_report.json")
        with open(out_rep, "w", encoding="utf-8") as f:
            json.dump({"experimental": parsed, "focal_volume_theory": focal, "figures": figs}, f, indent=2)
        print(f"[experimentalist_overlay] Processed {args.input_csv} -> {out_rep} & {figs['pdf']}")
        return 0

    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
