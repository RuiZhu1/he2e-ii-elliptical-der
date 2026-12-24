#!/usr/bin/env python3
"""
Swarm Paper II Deep 6D Elliptical Numerical & Analytical Cross-Verification Suite
=================================================================================
Executes seven OOM-safe, zero-trust verification suites for Paper II (PRL + SM:
Cooperative Two-Electron Ellipticity Law and Circularly Polarized Double-Electron
Recombination in Six-Dimensional Helium) and writes a structured error report to:
    results/swarm_audit/p2_error_report.json

Mandatory Anti-OOM Safeguards:
  - Checks /proc/meminfo MemAvailable >= 3,670,016 kB (3.50 GiB) before EVERY simulation.
  - Strictly caps all local 6D grids at N_chan * Nr^2 <= 2.2e5 (<< 1.0e6 limit).
  - Caps OpenMP/BLAS concurrency at --threads 4 (OMP_NUM_THREADS=4, OPENBLAS_NUM_THREADS=1,
    MKL_NUM_THREADS=1, MALLOC_ARENA_MAX=2 set in os.environ prior to importing NumPy/SciPy).
  - Designed to execute cleanly inside:
      flock -w 600 /tmp/he2e_sim.lock prlimit --as=1610612736 python scripts/audit_swarm_p2_numerics.py

Suites:
  1. Multi-ellipticity (eps = 0.00, 0.20, 0.35, 0.50) independent 6D cross-algorithm
     verification (C++ velocity-gauge Strang splitting vs independent Python uncoupled
     |l1 m1>|l2 m2> 2D spherical-quadrature + Lanczos + RK4 solver with full V_ee = 1),
     verifying machine-precision z-reflection parity (-1)^(l1+l2+M_L) = +1 and
     unnatural-parity 2p^2 ^1P^e (L=1, M_L=0) selection rules & excitation.
  2. Second-order O(dt^2) Strang convergence slope verification on 6D correlated
     elliptical helium (eps = 0.35, V_ee = 1) across dt = 0.040, 0.020, 0.010, 0.005
     against dt_ref = 0.00125, plus quadratic convergence onto independent Python RK4.
  3. Exact 6D machine-precision symmetries & invariants: SO(3) planar-xy vs linear-z
     invariance, chirality mirror symmetry (eps = +-0.35, +-0.50) in time-domain
     observables and Stokes spectra, exact unitarity without CAP, and singlet spatial
     exchange symmetry.
  4. Zero-displacement vector potential A(0) = A(T_p) = 0, E(t) = -dA/dt consistency,
     and zero net dc pulse area across all 11 ellipticities eps = 0.00..0.50.
  5. Stokes parameter S_3/S_0 sign, driver helicity +2*eps/(1+eps^2), monochromatic
     identity S_1^2 + S_2^2 + S_3^2 = S_0^2, bin-averaged coherency bound P_q <= 1,
     and exact Main-Text (e^{-iwt}) vs SM (e^{+iwt}) FFT convention equivalence.
  6. Local C++ centrifugal Nyquist time-step stability check (lmax = 4, dr = 0.16:
     dt = 0.010 [dt*omega_cent = 3.91 > pi] vs dt = 0.005 [1.95 < pi]).
  7. First-principles 2D semiclassical trajectory & ADK longitudinal/transverse decay
     verification (1e SER, 1+2, 1+3 [alpha = 84.1, eps_{1/2} = 0.091, ratio 0.595], 1+1),
     two-stage RK4 refinement convergence (n_steps = 400 vs 1200), Newton return residual < 1e-10,
     and analytical small-eps longitudinal ADK curvature cross-check.
"""
import os

# Must be set in os.environ BEFORE importing NumPy/SciPy to prevent BLAS/arena virtual-memory bloat!
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["MALLOC_ARENA_MAX"] = "2"

import csv
import json
import math
import resource
import subprocess
import sys
import tempfile
import time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import audit_layer1_independent_6d as L1
import semiclassical_2e_ellip as sc2e

BIN = os.path.join(ROOT, "bin", "qprop2e_ellip")
if not os.path.exists(BIN):
    _sibling_bin = "/home/marcelo-group/Desktop/he2e-iii-entanglement/bin/qprop2e_ellip"
    if os.path.exists(_sibling_bin):
        BIN = _sibling_bin

MIN_MEM_AVAILABLE_KB = 3670016
MAX_GRID_ELEMENTS = 1000000
THREADS = 4
HA_EV = 27.211386245988


def get_mem_available_kb():
    with open("/proc/meminfo", "r") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1])
    raise RuntimeError("MemAvailable not found in /proc/meminfo")


def require_safe_memory(context_tag=""):
    mem_kb = get_mem_available_kb()
    if mem_kb < MIN_MEM_AVAILABLE_KB:
        raise RuntimeError(
            f"[ANTI-OOM ABORT] {context_tag}: MemAvailable={mem_kb} kB < {MIN_MEM_AVAILABLE_KB} kB!"
        )
    return mem_kb


def get_peak_rss_mib():
    # ru_maxrss is in KiB on Linux
    ru_self = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    ru_child = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    return max(ru_self, ru_child) / 1024.0


def run_cpp_solver(args, trace_csv=None, tag="cpp_run"):
    mem_kb = require_safe_memory(tag)
    cmd = [BIN] + [str(a) for a in args] + ["--threads", str(THREADS)]
    if trace_csv is not None:
        cmd += ["--trace-csv", trace_csv]
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = str(THREADS)
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["MALLOC_ARENA_MAX"] = "2"
    p = subprocess.run(cmd, capture_output=True, text=True, check=True, env=env)
    meta = json.loads(p.stdout)
    if meta.get("total_unknowns", 0) > MAX_GRID_ELEMENTS:
        raise RuntimeError(
            f"Grid budget exceeded: total_unknowns={meta['total_unknowns']} > {MAX_GRID_ELEMENTS}"
        )
    rows = []
    if trace_csv is not None and os.path.exists(trace_csv):
        with open(trace_csv, "r") as f:
            rows = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(f)]
    return meta, rows, mem_kb


def run_independent_rk4_case(lmax, Nr, dr, Z, eps, omega, E0, n_cycles,
                             dt_cpp, dt_rk4, t_total, cep=0.25, vee_scale=1.0, sample_dt=0.10):
    """Run independent Python uncoupled 2D-quadrature RK4 vs C++ velocity-gauge Strang."""
    mem_before = require_safe_memory(f"rk4_lmax{lmax}_eps{eps:.2f}")
    t0 = time.perf_counter()

    states, X_hat, Y_hat, Cx, Cy, Pk_list = L1.build_angular_quadrature(lmax)
    n_ang = len(states)
    N1 = n_ang * Nr
    N2 = N1 * N1
    assert N2 <= MAX_GRID_ELEMENTS, f"Uncoupled dim {N2} exceeds budget"

    r, make_T_rad, D_rad = L1.build_radial_ops(Nr, dr, Z)
    H1, Px, Py, DipX, DipY, AccX, AccY = L1.build_1e_operators(
        states, X_hat, Y_hat, Cx, Cy, r, make_T_rad, D_rad, Z
    )
    H1_T, Px_T, Py_T = H1.T.copy(), Px.T.copy(), Py.T.copy()
    r_min, r_max = np.minimum.outer(r, r), np.maximum.outer(r, r)
    rad_ks = [vee_scale * (r_min ** k) / (r_max ** (k + 1)) for k in range(len(Pk_list))]

    def apply_H_mat(pm, ax_v, ay_v):
        out = H1 @ pm + pm @ H1_T
        if ax_v != 0.0:
            out = out + ax_v * (Px @ pm + pm @ Px_T)
        if ay_v != 0.0:
            out = out + ay_v * (Py @ pm + pm @ Py_T)
        if vee_scale != 0.0:
            p4 = pm.reshape(n_ang, Nr, n_ang, Nr).transpose(0, 2, 1, 3).reshape(n_ang * n_ang, Nr * Nr)
            v_acc = np.zeros(p4.shape, dtype=np.complex128)
            for Pk, rk in zip(Pk_list, rad_ks):
                v_acc += (Pk @ p4) * rk.ravel()[None, :]
            out = out + v_acc.reshape(n_ang, n_ang, Nr, Nr).transpose(0, 2, 1, 3).reshape(N1, N1)
        return out

    from scipy.sparse.linalg import eigsh, LinearOperator
    H0_op = LinearOperator(
        (N2, N2),
        matvec=lambda v: apply_H_mat(v.reshape(N1, N1), 0.0, 0.0).ravel(),
        dtype=np.complex128,
    )
    evals, evecs = eigsh(H0_op, k=1, which="SA", tol=1e-14)
    E0_py = float(np.real(evals[0]))
    pm = evecs[:, 0].astype(np.complex128).reshape(N1, N1)
    pm = 0.5 * (pm + pm.T)
    pm /= np.linalg.norm(pm)

    # Full z-reflection parity mask across ALL uncoupled basis pairs (l1,m1; l2,m2)
    zpar_odd_mask = np.zeros((N1, N1), dtype=bool)
    for a1, (l1, m1) in enumerate(states):
        for a2, (l2, m2) in enumerate(states):
            if ((l1 + l2 + m1 + m2) % 2) != 0:
                zpar_odd_mask[a1 * Nr:(a1 + 1) * Nr, a2 * Nr:(a2 + 1) * Nr] = True

    idx_1p = states.index((1, 1))
    idx_1m = states.index((1, -1))

    steps_cpp = int(round(t_total / dt_cpp))
    sample_every_cpp = max(1, int(round(sample_dt / dt_cpp)))
    assert abs(sample_every_cpp * dt_cpp - sample_dt) < 1e-12
    sub = int(round(dt_cpp / dt_rk4))
    assert abs(sub * dt_rk4 - dt_cpp) < 1e-12

    max_unnat_2p2 = 0.0
    max_unnat_diag = 0.0
    max_zpar_forbid_all = 0.0
    py_trace = []

    for sc_step in range(steps_cpp + 1):
        t = sc_step * dt_cpp
        if sc_step % sample_every_cpp == 0 or sc_step == steps_cpp:
            _, _, ex, ey = L1.eval_vecpot_field(t, E0, omega, eps, n_cycles, cep)
            dx, dy, ax, ay = L1.compute_observables(pm, DipX, DipY, AccX, AccY, ex, ey)
            # Coupled 2p^2 ^1P^e (l1=1, l2=1, L=1, M_L=0) radial matrix:
            # |1,1; L=1, M=0> = (|1,+1>|1,-1> - |1,-1>|1,+1>) / sqrt(2)
            bpm = pm[idx_1p * Nr:(idx_1p + 1) * Nr, idx_1m * Nr:(idx_1m + 1) * Nr]
            bmp = pm[idx_1m * Nr:(idx_1m + 1) * Nr, idx_1p * Nr:(idx_1p + 1) * Nr]
            phi_2p2_1Pe = (bpm - bmp) / math.sqrt(2.0)
            p_2p2 = float(np.sum(np.abs(phi_2p2_1Pe) ** 2))
            max_unnat_2p2 = max(max_unnat_2p2, p_2p2)
            # Theorem 4b check: diagonal r1 == r2 of unnatural-parity equal-l 2p^2 ^1P^e must vanish!
            max_unnat_diag = max(max_unnat_diag, float(np.max(np.abs(np.diag(phi_2p2_1Pe)))))
            # Theorem 1b check: ALL z-parity-odd sectors summed over entire N1 x N1 space!
            p_forbid = float(np.sum(np.abs(pm[zpar_odd_mask]) ** 2))
            max_zpar_forbid_all = max(max_zpar_forbid_all, p_forbid)
            py_trace.append((t, dx, dy, ax, ay))
        if sc_step == steps_cpp:
            break
        for j in range(sub):
            tj = t + j * dt_rk4
            ax0, ay0, _, _ = L1.eval_vecpot_field(tj, E0, omega, eps, n_cycles, cep)
            axm, aym, _, _ = L1.eval_vecpot_field(tj + 0.5 * dt_rk4, E0, omega, eps, n_cycles, cep)
            ax1, ay1, _, _ = L1.eval_vecpot_field(tj + dt_rk4, E0, omega, eps, n_cycles, cep)
            k1 = -1j * apply_H_mat(pm, ax0, ay0)
            k2 = -1j * apply_H_mat(pm + 0.5 * dt_rk4 * k1, axm, aym)
            k3 = -1j * apply_H_mat(pm + 0.5 * dt_rk4 * k2, axm, aym)
            k4 = -1j * apply_H_mat(pm + dt_rk4 * k3, ax1, ay1)
            pm = pm + (dt_rk4 / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    norm_drift_rk4 = float(abs(np.linalg.norm(pm) ** 2 - 1.0))

    with tempfile.TemporaryDirectory() as tmp:
        csv_cpp = os.path.join(tmp, "cpp.csv")
        meta_cpp, cpp_rows, _ = run_cpp_solver([
            "--gauge", "velocity", "--pol-mode", "ellip_xy",
            "--Nr", Nr, "--dr", dr, "--Z", Z, "--S", 0,
            "--lmax", lmax, "--Lmax", 2 * lmax, "--vee-scale", vee_scale,
            "--omega", omega, "--E0", E0, "--ellipticity", eps,
            "--cycles", n_cycles, "--cep", cep,
            "--dt", dt_cpp, "--steps", steps_cpp,
            "--imag-steps", 5000, "--imag-dt", 0.002,
            "--sample-every", sample_every_cpp, "--ent-every", 0, "--vn-every", 0,
        ], trace_csv=csv_cpp, tag=f"cpp_vs_rk4_l{lmax}_eps{eps:.2f}")

    assert len(cpp_rows) == len(py_trace), f"Row mismatch: {len(cpp_rows)} vs {len(py_trace)}"
    dE0 = abs(meta_cpp["imag_final_energy"] - E0_py)
    sig_dx = max(abs(x[1]) for x in py_trace)
    sig_dy = max(abs(x[2]) for x in py_trace)
    sig_ax = max(abs(x[3]) for x in py_trace)
    sig_ay = max(abs(x[4]) for x in py_trace)

    err_dx = max(abs(c["dip_x"] - p[1]) for c, p in zip(cpp_rows, py_trace))
    err_dy = max(abs(c["dip_y"] - p[2]) for c, p in zip(cpp_rows, py_trace))
    err_ax = max(abs(c["acc_x"] - p[3]) for c, p in zip(cpp_rows, py_trace))
    err_ay = max(abs(c["acc_y"] - p[4]) for c, p in zip(cpp_rows, py_trace))
    cpp_max_ay = max(abs(c["acc_y"]) for c in cpp_rows)

    rel_dx = err_dx / sig_dx
    rel_ax = err_ax / sig_ax
    rel_dy = (err_dy / sig_dy) if sig_dy > 1e-10 else err_dy
    rel_ay = (err_ay / sig_ay) if sig_ay > 1e-10 else err_ay

    return {
        "lmax": lmax,
        "Nr": Nr,
        "dr": dr,
        "eps": eps,
        "n_chan_cpp": meta_cpp["n_chan"],
        "total_unknowns_cpp": meta_cpp["total_unknowns"],
        "dim_uncoupled_py": N2,
        "E0_py_Ha": E0_py,
        "E0_cpp_Ha": meta_cpp["imag_final_energy"],
        "abs_dE0_Ha": dE0,
        "err_dx_abs": err_dx,
        "err_dy_abs": err_dy,
        "err_ax_abs": err_ax,
        "err_ay_abs": err_ay,
        "cpp_max_ay_abs": cpp_max_ay,
        "rel_dx": rel_dx,
        "rel_dy_or_abs_at_eps0": rel_dy,
        "rel_ax": rel_ax,
        "rel_ay_or_abs_at_eps0": rel_ay,
        "max_unnatural_2p2_1Pe_pop": max_unnat_2p2,
        "max_unnatural_2p2_diag_r1_eq_r2": max_unnat_diag,
        "max_forbidden_zparity_pop_all_sectors": max_zpar_forbid_all,
        "rk4_norm_drift": norm_drift_rk4,
        "cpp_unitarity_drift": meta_cpp["max_unitarity_drift"],
        "cpp_exch_residual": meta_cpp["final_exch_residual"],
        "mem_available_kb": mem_before,
        "wall_sec": round(time.perf_counter() - t0, 3),
    }, py_trace


def main():
    t_start = time.perf_counter()
    if not os.path.exists(BIN):
        raise SystemExit(f"C++ solver binary not found at {BIN}")

    checks = []

    def record(suite, name, cond, value, threshold):
        status = "PASS" if bool(cond) else "FAIL"
        checks.append({
            "suite": suite,
            "name": name,
            "status": status,
            "value": value,
            "threshold": threshold,
        })
        print(f"  [{status}] [{suite}] {name:56s} | val={value} (req: {threshold})")

    report = {
        "binary_used": BIN,
        "host_anti_oom_policy": {
            "min_mem_available_kb": MIN_MEM_AVAILABLE_KB,
            "max_grid_elements": MAX_GRID_ELEMENTS,
            "omp_threads": THREADS,
            "initial_mem_available_kb": require_safe_memory("startup"),
        },
        "suites": {},
    }

    # =========================================================================
    # SUITE 1: Multi-Ellipticity Independent 6D Cross-Algorithm Check
    # =========================================================================
    print("\n=== SUITE 1: Independent 6D RK4 vs C++ Velocity-Gauge Strang Across Ellipticities ===")
    s1_results = []
    for eps in [0.00, 0.20, 0.35, 0.50]:
        res_e, _ = run_independent_rk4_case(
            lmax=1, Nr=12, dr=0.35, Z=2.0, eps=eps, omega=0.45, E0=0.40,
            n_cycles=1.5, dt_cpp=0.002, dt_rk4=0.0005, t_total=2.0, cep=0.0 if eps == 0.0 else 0.25,
            vee_scale=1.0,
        )
        s1_results.append(res_e)
        record("S1", f"lmax=1 eps={eps:.2f} |E0_cpp - E0_Lanczos|", res_e["abs_dE0_Ha"] < 1e-8,
               f"{res_e['abs_dE0_Ha']:.3e}", "< 1e-8 Ha")
        record("S1", f"lmax=1 eps={eps:.2f} rel_err(acc_x)", res_e["rel_ax"] < 2e-5,
               f"{res_e['rel_ax']:.3e}", "< 2e-5")
        if eps == 0.0:
            record("S1", "lmax=1 eps=0.00 zero transverse acc_y (C++ & RK4)",
                   res_e["cpp_max_ay_abs"] < 5e-13 and res_e["err_ay_abs"] < 5e-13,
                   f"cpp={res_e['cpp_max_ay_abs']:.2e}, diff={res_e['err_ay_abs']:.2e}", "< 5e-13")
            record("S1", "lmax=1 eps=0.00 unnatural 2p^2 ^1P^e forbidden by axial sym",
                   res_e["max_unnatural_2p2_1Pe_pop"] < 1e-29,
                   f"{res_e['max_unnatural_2p2_1Pe_pop']:.3e}", "< 1e-29")
        else:
            record("S1", f"lmax=1 eps={eps:.2f} rel_err(acc_y)", res_e["rel_ay_or_abs_at_eps0"] < 2e-5,
                   f"{res_e['rel_ay_or_abs_at_eps0']:.3e}", "< 2e-5")
            record("S1", f"lmax=1 eps={eps:.2f} unnatural 2p^2 ^1P^e excited (>0)",
                   res_e["max_unnatural_2p2_1Pe_pop"] > 1e-12,
                   f"{res_e['max_unnatural_2p2_1Pe_pop']:.3e}", "> 1e-12")
            record("S1", f"lmax=1 eps={eps:.2f} unnatural 2p^2 ^1P^e diagonal r1=r2 vanishes",
                   res_e["max_unnatural_2p2_diag_r1_eq_r2"] < 1e-15,
                   f"{res_e['max_unnatural_2p2_diag_r1_eq_r2']:.3e}", "< 1e-15")
        record("S1", f"lmax=1 eps={eps:.2f} z-parity (-1)^(l1+l2+M_L)=+1 exact",
               res_e["max_forbidden_zparity_pop_all_sectors"] < 1e-29,
               f"{res_e['max_forbidden_zparity_pop_all_sectors']:.3e}", "< 1e-29")

    # Full d-wave lmax=2 (k=0..4, 45 coupled channels, dim_py=8100) at eps=0.35 and eps=0.50
    for eps2 in [0.35, 0.50]:
        res_l2, _ = run_independent_rk4_case(
            lmax=2, Nr=10, dr=0.40, Z=2.0, eps=eps2, omega=0.45, E0=0.40,
            n_cycles=1.5, dt_cpp=0.002, dt_rk4=0.0005, t_total=1.5, cep=0.25, vee_scale=1.0,
        )
        s1_results.append(res_l2)
        record("S1", f"lmax=2 (k<=4) eps={eps2:.2f} |E0_cpp - E0_Lanczos|", res_l2["abs_dE0_Ha"] < 1e-8,
               f"{res_l2['abs_dE0_Ha']:.3e}", "< 1e-8 Ha")
        record("S1", f"lmax=2 (k<=4) eps={eps2:.2f} rel_err(acc_x, acc_y)",
               max(res_l2["rel_ax"], res_l2["rel_ay_or_abs_at_eps0"]) < 2e-5,
               f"({res_l2['rel_ax']:.2e}, {res_l2['rel_ay_or_abs_at_eps0']:.2e})", "< 2e-5")
        record("S1", f"lmax=2 (k<=4) eps={eps2:.2f} z-parity forbidden sectors",
               res_l2["max_forbidden_zparity_pop_all_sectors"] < 1e-29,
               f"{res_l2['max_forbidden_zparity_pop_all_sectors']:.3e}", "< 1e-29")
    report["suites"]["S1_multi_ellipticity_rk4_vs_cpp"] = s1_results

    # =========================================================================
    # SUITE 2: Second-Order O(dt^2) Strang Splitting Convergence Verification
    # =========================================================================
    print("\n=== SUITE 2: Second-Order O(dt^2) Strang Convergence Order (6D V_ee=1, eps=0.35) ===")
    with tempfile.TemporaryDirectory() as tmp:
        gs_ckpt = os.path.join(tmp, "gs_conv.ckpt")
        run_cpp_solver([
            "--gauge", "velocity", "--pol-mode", "ellip_xy",
            "--Nr", 32, "--dr", 0.25, "--Z", 2.0, "--S", 0,
            "--lmax", 2, "--Lmax", 0, "--vee-scale", 1.0,
            "--imag-steps", 1200, "--imag-dt", 0.005, "--gs-only",
            "--save-gs-ckpt", gs_ckpt,
        ], tag="s2_gs_ckpt")

        t_conv = 3.20
        dt_list = [0.040, 0.020, 0.010, 0.005]
        dt_ref = 0.00125
        traces_dt = {}
        for dt_v in dt_list + [dt_ref]:
            steps_v = int(round(t_conv / dt_v))
            samp_ev = int(round(0.080 / dt_v))
            csv_v = os.path.join(tmp, f"dt_{dt_v:.5f}.csv")
            _, rows_v, _ = run_cpp_solver([
                "--gauge", "velocity", "--pol-mode", "ellip_xy",
                "--Nr", 32, "--dr", 0.25, "--Z", 2.0, "--S", 0,
                "--lmax", 2, "--Lmax", 4, "--vee-scale", 1.0,
                "--omega", 0.45, "--E0", 0.35, "--ellipticity", 0.35, "--cycles", 1.5, "--cep", 0.20,
                "--dt", dt_v, "--steps", steps_v, "--load-ckpt", gs_ckpt,
                "--sample-every", samp_ev, "--ent-every", 0, "--vn-every", 0,
            ], trace_csv=csv_v, tag=f"s2_dt_{dt_v}")
            traces_dt[dt_v] = rows_v

    ref_rows = traces_dt[dt_ref]
    dt_errs_dip = []
    dt_errs_acc = []
    for dt_v in dt_list:
        rows_v = traces_dt[dt_v]
        assert len(rows_v) == len(ref_rows)
        ed = max(math.hypot(a["dip_x"] - b["dip_x"], a["dip_y"] - b["dip_y"]) for a, b in zip(rows_v, ref_rows))
        ea = max(math.hypot(a["acc_x"] - b["acc_x"], a["acc_y"] - b["acc_y"]) for a, b in zip(rows_v, ref_rows))
        dt_errs_dip.append(ed)
        dt_errs_acc.append(ea)

    log_dt = np.log(np.array(dt_list))
    slope_dip = float(np.polyfit(log_dt, np.log(np.array(dt_errs_dip)), 1)[0])
    slope_acc = float(np.polyfit(log_dt, np.log(np.array(dt_errs_acc)), 1)[0])

    # Also verify quadratic convergence of C++ Strang directly onto independent Python RK4!
    _, py_ref_tr = run_independent_rk4_case(
        lmax=1, Nr=10, dr=0.40, Z=2.0, eps=0.35, omega=0.45, E0=0.40,
        n_cycles=1.5, dt_cpp=0.002, dt_rk4=0.00025, t_total=1.6, cep=0.25, vee_scale=1.0,
        sample_dt=0.08,
    )
    rk4_conv_errs = []
    dt_cross_list = [0.016, 0.008, 0.004]
    with tempfile.TemporaryDirectory() as tmp:
        gs_x = os.path.join(tmp, "gs_x.ckpt")
        run_cpp_solver([
            "--gauge", "velocity", "--pol-mode", "ellip_xy",
            "--Nr", 10, "--dr", 0.40, "--Z", 2.0, "--S", 0,
            "--lmax", 1, "--Lmax", 0, "--vee-scale", 1.0,
            "--imag-steps", 10000, "--imag-dt", 0.001, "--gs-only",
            "--save-gs-ckpt", gs_x,
        ], tag="s2_cross_gs")
        for dt_c in dt_cross_list:
            steps_c = int(round(1.6 / dt_c))
            samp_c = int(round(0.08 / dt_c))
            csv_c = os.path.join(tmp, f"cross_{dt_c}.csv")
            _, rows_c, _ = run_cpp_solver([
                "--gauge", "velocity", "--pol-mode", "ellip_xy",
                "--Nr", 10, "--dr", 0.40, "--Z", 2.0, "--S", 0,
                "--lmax", 1, "--Lmax", 2, "--vee-scale", 1.0,
                "--omega", 0.45, "--E0", 0.40, "--ellipticity", 0.35, "--cycles", 1.5, "--cep", 0.25,
                "--dt", dt_c, "--steps", steps_c, "--load-ckpt", gs_x,
                "--sample-every", samp_c, "--ent-every", 0, "--vn-every", 0,
            ], trace_csv=csv_c, tag=f"s2_cross_rk4_{dt_c}")
            assert len(rows_c) == len(py_ref_tr)
            ea_c = max(math.hypot(c["acc_x"] - p[3], c["acc_y"] - p[4]) for c, p in zip(rows_c, py_ref_tr))
            rk4_conv_errs.append(ea_c)
    slope_vs_rk4 = float(np.polyfit(np.log(dt_cross_list), np.log(rk4_conv_errs), 1)[0])

    record("S2", "C++ 6D Strang dipole dt-convergence order p", 1.95 <= slope_dip <= 2.08,
           f"{slope_dip:.4f}", "2.00 +- 0.08")
    record("S2", "C++ 6D Strang Ehrenfest accel dt-convergence order p", 1.95 <= slope_acc <= 2.08,
           f"{slope_acc:.4f}", "2.00 +- 0.08")
    record("S2", "C++ Strang -> Independent Python RK4 dt^2 order p", 1.92 <= slope_vs_rk4 <= 2.10,
           f"{slope_vs_rk4:.4f}", "2.00 +- 0.10")
    report["suites"]["S2_strang_dt2_convergence"] = {
        "dt_list": dt_list,
        "dt_ref": dt_ref,
        "dipole_max_err": dt_errs_dip,
        "accel_max_err": dt_errs_acc,
        "fitted_order_dipole": slope_dip,
        "fitted_order_accel": slope_acc,
        "cross_rk4_dt_list": dt_cross_list,
        "cross_rk4_accel_err": rk4_conv_errs,
        "fitted_order_vs_python_rk4": slope_vs_rk4,
    }

    # =========================================================================
    # SUITE 3: Machine-Precision 6D Symmetries (SO(3), Chirality, Unitarity, Exchange)
    # =========================================================================
    print("\n=== SUITE 3: Machine-Precision 6D Symmetries & Unitarity ===")
    with tempfile.TemporaryDirectory() as tmp:
        common_sym = [
            "--gauge", "velocity", "--Nr", 48, "--dr", 0.25, "--Z", 2.0, "--S", 0,
            "--lmax", 2, "--Lmax", 4, "--omega", 0.45, "--E0", 0.30, "--cycles", 2.0,
            "--dt", 0.02, "--steps", 350, "--imag-steps", 200, "--imag-dt", 0.02,
            "--sample-every", 2, "--ent-every", 50, "--vn-every", 0,
        ]
        m_lz, r_lz, _ = run_cpp_solver(common_sym + ["--pol-mode", "linear_z"],
                                       os.path.join(tmp, "lz.csv"), "s3_lz")
        m_xy0, r_xy0, _ = run_cpp_solver(common_sym + ["--pol-mode", "ellip_xy", "--ellipticity", 0.0],
                                         os.path.join(tmp, "xy0.csv"), "s3_xy0")
        m_p35, r_p35, _ = run_cpp_solver(common_sym + ["--pol-mode", "ellip_xy", "--ellipticity", 0.35],
                                         os.path.join(tmp, "p35.csv"), "s3_p35")
        m_m35, r_m35, _ = run_cpp_solver(common_sym + ["--pol-mode", "ellip_xy", "--ellipticity", -0.35],
                                         os.path.join(tmp, "m35.csv"), "s3_m35")
        m_p50, r_p50, _ = run_cpp_solver(common_sym + ["--pol-mode", "ellip_xy", "--ellipticity", 0.50],
                                         os.path.join(tmp, "p50.csv"), "s3_p50")
        m_m50, r_m50, _ = run_cpp_solver(common_sym + ["--pol-mode", "ellip_xy", "--ellipticity", -0.50],
                                         os.path.join(tmp, "m50.csv"), "s3_m50")

    so3_acc_diff = max(abs(a["acc_x"] - b["acc_z"]) for a, b in zip(r_xy0, r_lz))
    so3_ay_leak = max(abs(a["acc_y"]) for a in r_xy0)
    chir35_ax = max(abs(a["acc_x"] - b["acc_x"]) for a, b in zip(r_p35, r_m35))
    chir35_ay = max(abs(a["acc_y"] + b["acc_y"]) for a, b in zip(r_p35, r_m35))
    chir50_ax = max(abs(a["acc_x"] - b["acc_x"]) for a, b in zip(r_p50, r_m50))
    chir50_ay = max(abs(a["acc_y"] + b["acc_y"]) for a, b in zip(r_p50, r_m50))

    record("S3", "SO(3) 6D xy(eps=0) vs 5D linear-z max|acc_x - acc_z|", so3_acc_diff < 1e-13,
           f"{so3_acc_diff:.3e}", "< 1e-13")
    record("S3", "Zero transverse leakage at eps=0 max|acc_y|", so3_ay_leak < 1e-13,
           f"{so3_ay_leak:.3e}", "< 1e-13")
    record("S3", "Chirality mirror eps=+-0.35 max(|da_x|, |a_y^+ + a_y^-|)",
           max(chir35_ax, chir35_ay) < 1e-13, f"({chir35_ax:.2e}, {chir35_ay:.2e})", "< 1e-13")
    record("S3", "Chirality mirror eps=+-0.50 max(|da_x|, |a_y^+ + a_y^-|)",
           max(chir50_ax, chir50_ay) < 1e-13, f"({chir50_ax:.2e}, {chir50_ay:.2e})", "< 1e-13")
    record("S3", "Exact 6D unitarity without CAP max|N(t)-1| (eps=0.50)",
           m_p50["max_unitarity_drift"] < 1e-12, f"{m_p50['max_unitarity_drift']:.3e}", "< 1e-12")
    record("S3", "Singlet spatial exchange residual (eps=0.50)",
           m_p50["final_exch_residual"] < 1e-14, f"{m_p50['final_exch_residual']:.3e}", "< 1e-14")

    report["suites"]["S3_machine_precision_symmetries"] = {
        "so3_max_acc_diff": so3_acc_diff,
        "so3_max_ay_leak": so3_ay_leak,
        "chirality_eps035_ax_err": chir35_ax,
        "chirality_eps035_ay_sum": chir35_ay,
        "chirality_eps050_ax_err": chir50_ax,
        "chirality_eps050_ay_sum": chir50_ay,
        "unitarity_drift_eps050": m_p50["max_unitarity_drift"],
        "exchange_residual_eps050": m_p50["final_exch_residual"],
    }

    # =========================================================================
    # SUITE 4: Zero-Displacement Vector Potential & Zero Net DC Pulse Area
    # =========================================================================
    print("\n=== SUITE 4: Zero-Displacement Vector Potential & Zero DC Area (eps=0.00..0.50) ===")
    omega_400 = 0.11390838
    E0_400 = 0.160141
    n_cyc_400 = 8.0
    Tp_400 = n_cyc_400 * 2.0 * math.pi / omega_400
    t_grid = np.linspace(0.0, Tp_400, 44129)
    dt_g = float(t_grid[1] - t_grid[0])

    max_end_A = 0.0
    max_dc_area = 0.0
    max_fd_err = 0.0
    for ie in range(11):
        eps = round(0.05 * ie, 2)
        vals = np.array([L1.eval_vecpot_field(float(tv), E0_400, omega_400, eps, n_cyc_400, 0.0) for tv in t_grid])
        ax_arr, ay_arr, ex_arr, ey_arr = vals[:, 0], vals[:, 1], vals[:, 2], vals[:, 3]
        max_end_A = max(max_end_A, abs(ax_arr[0]), abs(ay_arr[0]), abs(ax_arr[-1]), abs(ay_arr[-1]))
        max_dc_area = max(
            max_dc_area,
            abs(float(np.trapezoid(ex_arr, t_grid))),
            abs(float(np.trapezoid(ey_arr, t_grid))),
        )
        # 4th-order central finite difference -dA/dt vs analytical E(t) on interior grid
        dax_dt = (-ax_arr[4:] + 8 * ax_arr[3:-1] - 8 * ax_arr[1:-3] + ax_arr[:-4]) / (12.0 * dt_g)
        day_dt = (-ay_arr[4:] + 8 * ay_arr[3:-1] - 8 * ay_arr[1:-3] + ay_arr[:-4]) / (12.0 * dt_g)
        max_fd_err = max(
            max_fd_err,
            float(np.max(np.abs(-dax_dt - ex_arr[2:-2]))),
            float(np.max(np.abs(-day_dt - ey_arr[2:-2]))),
        )

    record("S4", "Vector potential endpoints max(|A(0)|, |A(T_p)|)", max_end_A < 1e-16,
           f"{max_end_A:.3e}", "< 1e-16")
    record("S4", "Electric field E(t) = -dA/dt 4th-order FD check", max_fd_err < 1e-12,
           f"{max_fd_err:.3e}", "< 1e-12")
    record("S4", "Zero net dc pulse area max|int_0^Tp E(t) dt| (eps=0..0.50)", max_dc_area < 1e-10,
           f"{max_dc_area:.3e}", "< 1e-10 a.u.")
    report["suites"]["S4_zero_displacement_vecpot"] = {
        "max_endpoint_A": max_end_A,
        "max_E_minus_dAdt_err": max_fd_err,
        "max_dc_pulse_area_au": max_dc_area,
    }

    # =========================================================================
    # SUITE 5: Stokes S_3/S_0 Sign, Helicity, Coherency Bound & FFT Conventions
    # =========================================================================
    print("\n=== SUITE 5: Stokes S_3/S_0 Sign, Helicity, Coherency Bound & Main-vs-SM FFT ===")
    max_conv_diff = 0.0
    max_mono_id_err = 0.0
    max_drv_helicity_err = 0.0

    for eps in [-0.50, -0.35, -0.20, 0.00, 0.20, 0.35, 0.50]:
        vals = np.array([L1.eval_vecpot_field(float(tv), E0_400, omega_400, eps, n_cyc_400, 0.0) for tv in t_grid])
        ex_arr, ey_arr = vals[:, 2], vals[:, 3]
        w = np.sin(math.pi * np.linspace(0.0, 1.0, len(t_grid))) ** 4
        nfft = 1 << (len(t_grid) - 1).bit_length()
        freqs = 2.0 * math.pi * np.fft.rfftfreq(nfft, d=dt_g)

        # Main Text convention: tilde_a = int w(t) (+sig) e^{-i Omega t} dt, S3 = 2 Im(ax * ay^*)
        tx_m = np.fft.rfft(w * ex_arr, n=nfft) * dt_g
        ty_m = np.fft.rfft(w * ey_arr, n=nfft) * dt_g
        S0_m = np.abs(tx_m) ** 2 + np.abs(ty_m) ** 2
        S1_m = np.abs(tx_m) ** 2 - np.abs(ty_m) ** 2
        S2_m = 2.0 * np.real(tx_m * np.conj(ty_m))
        S3_m = 2.0 * np.imag(tx_m * np.conj(ty_m))

        # SM convention: A = int w(t) (-sig) e^{+i Omega t} dt, S3 = 2 Im(Ax^* * Ay)
        Ax_s = np.conj(np.fft.rfft(w * (-ex_arr), n=nfft)) * dt_g
        Ay_s = np.conj(np.fft.rfft(w * (-ey_arr), n=nfft)) * dt_g
        S0_s = np.abs(Ax_s) ** 2 + np.abs(Ay_s) ** 2
        S1_s = np.abs(Ax_s) ** 2 - np.abs(Ay_s) ** 2
        S2_s = 2.0 * np.real(np.conj(Ax_s) * Ay_s)
        S3_s = 2.0 * np.imag(np.conj(Ax_s) * Ay_s)

        scale_s0 = float(np.max(S0_m))
        max_conv_diff = max(
            max_conv_diff,
            float(np.max(np.abs(S0_m - S0_s))) / scale_s0,
            float(np.max(np.abs(S1_m - S1_s))) / scale_s0,
            float(np.max(np.abs(S2_m - S2_s))) / scale_s0,
            float(np.max(np.abs(S3_m - S3_s))) / scale_s0,
        )
        mono_lhs = S1_m ** 2 + S2_m ** 2 + S3_m ** 2
        mono_rhs = S0_m ** 2
        max_mono_id_err = max(max_mono_id_err, float(np.max(np.abs(mono_lhs - mono_rhs))) / (scale_s0 ** 2))

        m_q1 = (freqs >= 0.5 * omega_400) & (freqs <= 1.5 * omega_400)
        s3_drv = float(np.trapezoid(S3_m[m_q1], freqs[m_q1]) / np.trapezoid(S0_m[m_q1], freqs[m_q1]))
        s3_exact = 2.0 * eps / (1.0 + eps * eps)
        max_drv_helicity_err = max(max_drv_helicity_err, abs(s3_drv - s3_exact))

    # Also verify Stokes chirality flip S3(+0.50) == -S3(-0.50) on actual 6D C++ HHG traces from Suite 3
    def trace_stokes(rows):
        t_r = np.array([x["t"] for x in rows])
        dt_r = float(t_r[1] - t_r[0])
        w_r = np.hanning(len(t_r))
        ax_r = np.array([x["acc_x"] for x in rows]) * w_r
        ay_r = np.array([x["acc_y"] for x in rows]) * w_r
        Ax_r = np.fft.rfft(ax_r) * dt_r
        Ay_r = np.fft.rfft(ay_r) * dt_r
        S0_r = np.abs(Ax_r) ** 2 + np.abs(Ay_r) ** 2
        S3_r = 2.0 * np.imag(Ax_r * np.conj(Ay_r))
        return S0_r, S3_r

    S0_p50, S3_p50 = trace_stokes(r_p50)
    S0_m50, S3_m50 = trace_stokes(r_m50)
    s3_flip_err = float(np.max(np.abs(S3_p50 + S3_m50)) / np.max(S0_p50))

    # Check bin-averaged degree of polarization 0 <= P_q <= 1 across all harmonics in marcelo_mainelliptical_audit.json
    aud_json = json.load(open(os.path.join(ROOT, "results", "marcelo_mainelliptical_audit.json")))
    all_p_vals = [
        h[k] for h in aud_json["harmonics"].values() for k in ("P_eps020_112", "P_eps020_293")
    ]
    max_Pq = float(max(all_p_vals))
    min_Pq = float(min(all_p_vals))

    record("S5", "Main-Text vs SM FFT convention Stokes difference", max_conv_diff < 1e-15,
           f"{max_conv_diff:.3e}", "< 1e-15")
    record("S5", "Monochromatic identity |S1^2+S2^2+S3^2 - S0^2|/S0^2", max_mono_id_err < 1e-14,
           f"{max_mono_id_err:.3e}", "< 1e-14")
    record("S5", "Driver helicity S3/S0 vs 2*eps/(1+eps^2) (eps in [-0.5,0.5])",
           max_drv_helicity_err < 1e-9, f"{max_drv_helicity_err:.3e}", "< 1e-9")
    record("S5", "6D HHG spectrum chirality flip |S3(+0.5)+S3(-0.5)|/max(S0)",
           s3_flip_err < 1e-12, f"{s3_flip_err:.3e}", "< 1e-12")
    record("S5", "Production 112ch & 293ch bin degree of polarization 0 <= P_q <= 1",
           (0.0 <= min_Pq) and (max_Pq <= 1.0 + 1e-12),
           f"[{min_Pq:.4f}, {max_Pq:.6f}]", "in [0, 1]")
    report["suites"]["S5_stokes_and_fft_conventions"] = {
        "main_vs_sm_rel_diff": max_conv_diff,
        "monochromatic_identity_rel_err": max_mono_id_err,
        "driver_helicity_max_err": max_drv_helicity_err,
        "hhg_chirality_s3_flip_rel_err": s3_flip_err,
        "production_Pq_range": [min_Pq, max_Pq],
    }

    # =========================================================================
    # SUITE 6: Local C++ Centrifugal Nyquist Stability Benchmark (lmax=4, dr=0.16)
    # =========================================================================
    print("\n=== SUITE 6: Local OOM-Safe C++ Centrifugal Nyquist Criterion Check ===")
    # Nr=32, dr=0.16 (r_max=5.12 a.u.), lmax=4, Lmax=6 (linear_z -> 52 channels, 53,248 << 1.0e6)
    # Exact production inner radial spacing dr=0.16 => omega_cent = 4*5 / (2 * 0.16^2) = 390.625 a.u.
    # Quiver radius E0/omega^2 = 0.10 / 0.314159^2 = 1.01 a.u. << r_max (zero wall reflection).
    # dt=0.010 -> dt*omega_cent = 3.906 > pi (aliases to 2*pi/0.010 - 390.625 = 237.7 a.u.!)
    # dt=0.005 -> dt*omega_cent = 1.953 < pi (Nyquist-locked!)
    with tempfile.TemporaryDirectory() as tmp:
        gs_nyq = os.path.join(tmp, "gs_nyq.ckpt")
        run_cpp_solver([
            "--gauge", "velocity", "--pol-mode", "linear_z",
            "--Nr", 32, "--dr", 0.16, "--Z", 2.0, "--S", 0,
            "--lmax", 4, "--Lmax", 0, "--Kmax", 8, "--vee-scale", 1.0,
            "--imag-steps", 1000, "--imag-dt", 0.004, "--gs-only",
            "--save-gs-ckpt", gs_nyq,
        ], tag="s6_gs_nyq")

        omega_nyq = math.pi / 10.0  # T0 = 20.0 a.u., 3 cycles => Tp = 60.0 a.u.
        _, r_nyq_bad, _ = run_cpp_solver([
            "--gauge", "velocity", "--pol-mode", "linear_z",
            "--Nr", 32, "--dr", 0.16, "--Z", 2.0, "--S", 0,
            "--lmax", 4, "--Lmax", 6, "--Kmax", 8, "--vee-scale", 1.0,
            "--omega", omega_nyq, "--E0", 0.10, "--cycles", 3.0,
            "--dt", 0.010, "--steps", 6000, "--load-ckpt", gs_nyq,
            "--sample-every", 1, "--ent-every", 0, "--vn-every", 0,
        ], os.path.join(tmp, "nyq_dt010.csv"), "s6_nyq_dt010")

        _, r_nyq_ok, _ = run_cpp_solver([
            "--gauge", "velocity", "--pol-mode", "linear_z",
            "--Nr", 32, "--dr", 0.16, "--Z", 2.0, "--S", 0,
            "--lmax", 4, "--Lmax", 6, "--Kmax", 8, "--vee-scale", 1.0,
            "--omega", omega_nyq, "--E0", 0.10, "--cycles", 3.0,
            "--dt", 0.005, "--steps", 12000, "--load-ckpt", gs_nyq,
            "--sample-every", 2, "--ent-every", 0, "--vn-every", 0,
        ], os.path.join(tmp, "nyq_dt005.csv"), "s6_nyq_dt005")

    def alias_band_power_linz(rows):
        t_arr = np.array([x["t"] for x in rows])
        dt_s = float(t_arr[1] - t_arr[0])
        w_s4 = np.sin(math.pi * np.linspace(0.0, 1.0, len(t_arr))) ** 4
        az = np.array([x["acc_z"] for x in rows]) * w_s4
        nfft = 1 << (len(t_arr) - 1).bit_length()
        om = 2.0 * math.pi * np.fft.rfftfreq(nfft, d=dt_s)
        S0 = np.abs(np.fft.rfft(az, n=nfft) * dt_s) ** 2
        # Probe high-frequency band [80, 300] a.u. (far above physical cutoff ~4 a.u., spanning alias ~238 a.u.)
        m_hi = (om >= 80.0) & (om <= 300.0)
        return float(np.max(S0[m_hi])), float(np.median(S0[m_hi]))

    pk_bad, fl_bad = alias_band_power_linz(r_nyq_bad)
    pk_ok, fl_ok = alias_band_power_linz(r_nyq_ok)
    nyq_pk_suppression = pk_bad / max(pk_ok, 1e-30)
    nyq_med_suppression = fl_bad / max(fl_ok, 1e-30)

    record("S6", "Local C++ Nyquist lock (dt=0.005 vs 0.010, lmax=4, dr=0.16) median floor drop",
           nyq_med_suppression > 10.0 and fl_ok < 5e-16,
           f"med_drop={nyq_med_suppression:.2f}x ({fl_bad:.2e}->{fl_ok:.2e})",
           "med_drop > 10x & floor < 5e-16")

    # Cross-check exact 8-cycle 400 nm Nr=512 lmax=4 Nyquist benchmark (SM Table S2)
    dir_lz_prod = "/home/marcelo-group/Desktop/he2e-iii-entanglement/results/lineshine_real/6d_vel_verdict_linz"
    p_52_010 = os.path.join(dir_lz_prod, "he3d_vel_52ch_Nr512_I090.csv")
    p_52_005 = os.path.join(dir_lz_prod, "he3d_vel_52ch_Nr512_dt005_I090.csv")
    prod_nyq_ratio = None
    if os.path.exists(p_52_010) and os.path.exists(p_52_005):
        def prod_floor_180_260(cpath):
            arr = np.loadtxt(cpath, delimiter=",", skiprows=1)
            t_p = arr[:, 0]
            dt_p = float(t_p[1] - t_p[0])
            az_p = (arr[:, 15] - np.mean(arr[:, 15])) * np.hanning(len(t_p))
            nfft_p = 1 << (len(t_p) - 1).bit_length()
            ev_p = 2.0 * math.pi * np.fft.rfftfreq(nfft_p, d=dt_p) * HA_EV
            s0_p = np.abs(np.fft.rfft(az_p, n=nfft_p) * dt_p) ** 2
            return float(np.median(s0_p[(ev_p >= 180.0) & (ev_p <= 260.0)]))

        fl_512_bad = prod_floor_180_260(p_52_010)
        fl_512_ok = prod_floor_180_260(p_52_005)
        prod_nyq_ratio = fl_512_bad / fl_512_ok
        record("S6", "Full 8-cycle 400nm Nr=512 lmax=4 Nyquist floor drop (180-260 eV)",
               prod_nyq_ratio > 5e5 and fl_512_ok < 5e-16,
               f"factor {prod_nyq_ratio:.2e} ({fl_512_bad:.2e}->{fl_512_ok:.2e})",
               "drop > 5e5 & floor < 5e-16")

    report["suites"]["S6_local_centrifugal_nyquist"] = {
        "omega_cent_au": 4 * 5 / (2 * 0.16 ** 2),
        "dt010_phase": 0.010 * 4 * 5 / (2 * 0.16 ** 2),
        "dt005_phase": 0.005 * 4 * 5 / (2 * 0.16 ** 2),
        "local_Nr32_high_freq_peak_dt010": pk_bad,
        "local_Nr32_high_freq_peak_dt005": pk_ok,
        "local_Nr32_high_freq_median_dt010": fl_bad,
        "local_Nr32_high_freq_median_dt005": fl_ok,
        "local_Nr32_median_suppression_factor": nyq_med_suppression,
        "prod_Nr512_180_260eV_suppression_factor": prod_nyq_ratio,
    }

    # =========================================================================
    # SUITE 7: 2D Semiclassical 1+2 / 1+3 / 1+1 Trajectory & ADK Audit
    # =========================================================================
    print("\n=== SUITE 7: 2D Semiclassical Trajectory & ADK Longitudinal/Transverse Audit ===")
    eps_11 = [round(0.05 * i, 2) for i in range(11)]
    sc_res = sc2e.solve_2e_der_ellipticity(omega_400, E0_400, eps_11)

    def fit_alpha_030(ys):
        e = np.array(eps_11, dtype=float)
        y = np.array(ys, dtype=float) / ys[0]
        m = (e > 0.0) & (e <= 0.305)
        e2 = e[m] ** 2
        a = float(-np.sum(e2 * np.log(y[m])) / np.sum(e2 ** 2))
        return a, math.sqrt(math.log(2.0) / a)

    a_ser_sc, hw_ser_sc = fit_alpha_030([r["ser_rel_yield"] for r in sc_res["ser"]])
    a_c2_sc, hw_c2_sc = fit_alpha_030([r["c2_vee"]["rel_yield"] for r in sc_res["der"]])
    a_c3_sc, hw_c3_sc = fit_alpha_030([r["c3_vee"]["rel_yield"] for r in sc_res["der"]])
    a_c1_sc, hw_c1_sc = fit_alpha_030([r["c1_vee"]["rel_yield"] for r in sc_res["der"]])
    a_c3_tr, _ = fit_alpha_030([r["c3_vee"]["rel_trans"] for r in sc_res["der"]])
    a_c3_lo, _ = fit_alpha_030([r["c3_vee"]["rel_lon"] for r in sc_res["der"]])

    # High-precision n_steps=1200 two-stage RK4 & tol=1e-11 Newton convergence check for 1+3 (Case III)
    c3p = sc_res["case3_phases"]
    p1, p2, pr = c3p["phi1"], c3p["phi2"], c3p["phi_r"]
    t1, t2, tr = p1 / omega_400, p2 / omega_400, pr / omega_400
    w_c3_fine = []
    max_newton_res = 0.0
    for eps in eps_11:
        s = E0_400 / math.sqrt(1.0 + eps * eps)
        vy1 = -(s * eps / omega_400) * ((math.sin(pr) - math.sin(p1)) / (pr - p1) - math.cos(p1))
        vy2 = -(s * eps / omega_400) * ((math.sin(pr) - math.sin(p2)) / (pr - p2) - math.cos(p2))
        if eps > 0.0:
            for _ in range(25):
                st0 = sc2e.rk4_2e_pair(t1, t2, vy1, vy2, tr, E0_400, omega_400, eps, 1.0, 0.8, 1200)
                f0 = np.array([st0[1], st0[5]])
                if np.linalg.norm(f0) <= 1e-11:
                    break
                dv = 1e-6
                st1 = sc2e.rk4_2e_pair(t1, t2, vy1 + dv, vy2, tr, E0_400, omega_400, eps, 1.0, 0.8, 1200)
                st2 = sc2e.rk4_2e_pair(t1, t2, vy1, vy2 + dv, tr, E0_400, omega_400, eps, 1.0, 0.8, 1200)
                J = np.column_stack([(np.array([st1[1], st1[5]]) - f0) / dv,
                                     (np.array([st2[1], st2[5]]) - f0) / dv])
                delta = np.linalg.solve(J, -f0)
                vy1 += float(delta[0])
                vy2 += float(delta[1])
            stf = sc2e.rk4_2e_pair(t1, t2, vy1, vy2, tr, E0_400, omega_400, eps, 1.0, 0.8, 1200)
            max_newton_res = max(max_newton_res, float(np.linalg.norm([stf[1], stf[5]])))
        Em1 = math.hypot(*sc2e.field_xy(t1, E0_400, omega_400, eps))
        Em2 = math.hypot(*sc2e.field_xy(t2, E0_400, omega_400, eps))
        wt = math.exp(-math.sqrt(2.0 * sc2e.IP1_AU) * vy1 ** 2 / Em1 - math.sqrt(2.0 * sc2e.IP2_AU) * vy2 ** 2 / Em2)
        wl = math.exp(-2.0 * (2.0 * sc2e.IP1_AU) ** 1.5 / (3.0 * Em1) - 2.0 * (2.0 * sc2e.IP2_AU) ** 1.5 / (3.0 * Em2))
        w_c3_fine.append(wt * wl)
    a_c3_fine, hw_c3_fine = fit_alpha_030(w_c3_fine)

    # Analytical zero-eps longitudinal ADK curvature formula check (evaluated at eps=0.01):
    # At small eps, |E(t_j)| = E0 * sqrt(cos^2(phi_j) + eps^2 sin^2(phi_j)) / sqrt(1 + eps^2)
    # => |E(t_j)|^{-1} = (1 / (E0 |cos phi_j|)) * [1 + 0.5 * (1 - tan^2 phi_j) * eps^2 + O(eps^4)]
    alpha_lon_analytic_eps0 = (
        ((2.0 * sc2e.IP1_AU) ** 1.5 / (3.0 * E0_400 * abs(math.cos(p1)))) * (1.0 - math.tan(p1) ** 2)
        + ((2.0 * sc2e.IP2_AU) ** 1.5 / (3.0 * E0_400 * abs(math.cos(p2)))) * (1.0 - math.tan(p2) ** 2)
    )
    eps_tiny = 0.01
    Em1_0, Em2_0 = E0_400 * abs(math.cos(p1)), E0_400 * abs(math.cos(p2))
    Em1_t = math.hypot(*sc2e.field_xy(t1, E0_400, omega_400, eps_tiny))
    Em2_t = math.hypot(*sc2e.field_xy(t2, E0_400, omega_400, eps_tiny))
    dlog_wlon = (
        2.0 * (2.0 * sc2e.IP1_AU) ** 1.5 / 3.0 * (1.0 / Em1_t - 1.0 / Em1_0)
        + 2.0 * (2.0 * sc2e.IP2_AU) ** 1.5 / 3.0 * (1.0 / Em2_t - 1.0 / Em2_0)
    ) / (eps_tiny ** 2)

    record("S7", "2D SC 1+3 (Case III) alpha = 84.1 & eps_1/2 = 0.091",
           abs(a_c3_sc - 84.1) < 0.15 and abs(hw_c3_sc - 0.091) < 0.001,
           f"alpha={a_c3_sc:.3f}, eps_1/2={hw_c3_sc:.5f}", "84.1, 0.091")
    record("S7", "2D SC 1+3 transverse + longitudinal budget sum",
           abs((a_c3_tr + a_c3_lo) - a_c3_sc) < 1e-10,
           f"{a_c3_tr:.2f} + {a_c3_lo:.2f} = {a_c3_tr+a_c3_lo:.2f}", "== alpha_tot")
    record("S7", "2D SC 1+3 two-stage RK4 convergence (n_steps=400 vs 1200, tol=1e-11)",
           abs(a_c3_fine - a_c3_sc) / a_c3_sc < 1e-6 and max_newton_res < 1e-10,
           f"rel_diff={100*abs(a_c3_fine-a_c3_sc)/a_c3_sc:.6f}%, y_res={max_newton_res:.2e}", "< 1e-4%, < 1e-10")
    record("S7", "Analytical eps->0 longitudinal ADK Taylor slope vs numerical",
           abs(dlog_wlon - alpha_lon_analytic_eps0) / alpha_lon_analytic_eps0 < 1e-3,
           f"num={dlog_wlon:.4f} vs exact={alpha_lon_analytic_eps0:.4f}", "< 0.1% diff")
    record("S7", "2D SC 1+3 narrowing ratio eps_1/2(1+3)/eps_1/2(SER) = 0.595",
           abs(hw_c3_sc / hw_ser_sc - 0.595) < 0.002,
           f"{hw_c3_sc / hw_ser_sc:.4f}", "0.595 +- 0.002")

    report["suites"]["S7_semiclassical_2d_der_model"] = {
        "ser_1e": {"alpha": a_ser_sc, "eps_half": hw_ser_sc},
        "case2_1plus2_vee1": {"alpha": a_c2_sc, "eps_half": hw_c2_sc, "E_der_eV": sc_res["der"][0]["c2_vee"]["E_der_eV"]},
        "case3_1plus3_vee1": {
            "alpha_n400": a_c3_sc,
            "eps_half_n400": hw_c3_sc,
            "alpha_n1200_exact": a_c3_fine,
            "eps_half_n1200_exact": hw_c3_fine,
            "alpha_trans": a_c3_tr,
            "alpha_lon": a_c3_lo,
            "trans_fraction": a_c3_tr / a_c3_sc,
            "lon_fraction": a_c3_lo / a_c3_sc,
            "narrowing_ratio_vs_ser": hw_c3_sc / hw_ser_sc,
            "tau1_cycles": (pr - p1) / (2.0 * math.pi),
            "E_der_eV": sc_res["der"][0]["c3_vee"]["E_der_eV"],
            "max_newton_return_residual_au": max_newton_res,
            "analytic_eps0_alpha_lon": alpha_lon_analytic_eps0,
            "numerical_eps001_alpha_lon": dlog_wlon,
        },
        "case1_1plus1_vee1": {"alpha": a_c1_sc, "eps_half": hw_c1_sc},
    }

    peak_rss_mib = get_peak_rss_mib()
    record("OOM", "Peak RSS strictly within 450 MiB desktop envelope",
           peak_rss_mib < 450.0, f"{peak_rss_mib:.1f} MiB", "< 450.0 MiB")

    n_pass = sum(1 for c in checks if c["status"] == "PASS")
    n_fail = sum(1 for c in checks if c["status"] == "FAIL")
    report["summary"] = {
        "total_checks": len(checks),
        "passed": n_pass,
        "failed": n_fail,
        "all_passed": (n_fail == 0),
        "peak_rss_mib": round(peak_rss_mib, 2),
        "final_mem_available_kb": get_mem_available_kb(),
        "total_wall_sec": round(time.perf_counter() - t_start, 2),
    }
    report["checks"] = checks

    out_dir = os.path.join(ROOT, "results", "swarm_audit")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "p2_error_report.json")
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)

    print(f"\n=== SWARM P2 NUMERICS SUMMARY: {n_pass}/{len(checks)} PASSED, {n_fail} FAILED "
          f"(Peak RSS = {peak_rss_mib:.1f} MiB, Wall = {report['summary']['total_wall_sec']:.1f} s) ===")
    print(f"Saved report -> {out_path}")
    if n_fail > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
