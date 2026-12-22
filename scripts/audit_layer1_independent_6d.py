#!/usr/bin/env python3
"""
Layer 1 Zero-Trust Independent 6D Two-Electron Verification Solver (Fast & Exact)
=================================================================================
Completely independent second-algorithm reference implementation in pure
Python/NumPy/SciPy to cross-check the production C++ HPC solver (bin/qprop2e_ellip)
in the previously untested regime: FULL V_ee = 1 AND strong elliptical
polarization (eps = 0.35, CEP = 0.25, exciting BOTH natural and unnatural parity!).

Independent differences from C++ (qprop2e_ellip_core.cpp):
  1. Uncoupled |l1 m1>|l2 m2> basis (NO bipolar harmonics, NO Clebsch-Gordan,
     NO Wigner 3j/6j, NO z-reflection parity halving).
  2. Angular matrix elements (<l'm'|x|lm>, <l'm'|y|lm>, <l'm'|Y_kq|lm>):
     exact 2D Gauss-Legendre x Fourier quadrature of scipy.special.sph_harm_y on S^2.
  3. Direct velocity-gauge H_int(t) = A_x(t)(p_1x+p_2x) + A_y(t)(p_1y+p_2y)
     (NO rotational covariance exp(-i theta L_z) x exp(+i theta L_z)).
  4. Ground state: exact eigensolver (eigh / eigsh) to 1e-14.
  5. Time propagation: textbook 4th-order Runge-Kutta (RK4) on full uncoupled H(t)
     (NO Strang splitting, NO Chebyshev polynomial, NO Thomas tridiagonal).
  6. Full two-electron wavefunction fidelity check: exact norm, dipole, Ehrenfest
     acceleration, and unnatural-parity channel populations (no entanglement observable
     needed for the pure-ellipticity PRL).
"""
import csv
import json
import math
import os
import subprocess
import tempfile
import time
import numpy as np
from scipy.special import sph_harm_y
from scipy.sparse.linalg import eigsh, LinearOperator

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN = os.path.join(ROOT, "bin", "qprop2e_ellip")
if not os.path.exists(BIN):
    _fallback = "/home/marcelo-group/Desktop/he2e-iii-entanglement/bin/qprop2e_ellip"
    if os.path.exists(_fallback):
        BIN = _fallback


def build_angular_quadrature(lmax):
    states = [(l, m) for l in range(lmax + 1) for m in range(-l, l + 1)]
    n_ang = len(states)
    n_th = max(24, 4 * lmax + 8)
    n_ph = max(48, 8 * lmax + 8)
    mu, w_mu = np.polynomial.legendre.leggauss(n_th)
    th = np.arccos(mu)
    ph = np.linspace(0.0, 2.0 * np.pi, n_ph, endpoint=False)
    w_ph = 2.0 * np.pi / n_ph
    TH, PH = np.meshgrid(th, ph, indexing="ij")
    W = np.outer(w_mu, np.full(n_ph, w_ph))

    Y = np.zeros((n_ang, n_th, n_ph), dtype=np.complex128)
    for idx, (l, m) in enumerate(states):
        Y[idx] = sph_harm_y(l, m, TH, PH)

    gram = np.einsum("aij,bij,ij->ab", Y.conj(), Y, W)
    assert np.max(np.abs(gram - np.eye(n_ang))) < 1e-14

    X_hat = np.einsum("aij,ij,bij,ij->ab", Y.conj(), np.sin(TH) * np.cos(PH), Y, W)
    Y_hat = np.einsum("aij,ij,bij,ij->ab", Y.conj(), np.sin(TH) * np.sin(PH), Y, W)
    L2 = np.diag([l * (l + 1.0) for (l, m) in states])
    Cx = 0.5j * (L2 @ X_hat - X_hat @ L2)
    Cy = 0.5j * (L2 @ Y_hat - Y_hat @ L2)
    assert np.max(np.abs(Cx - Cx.conj().T)) < 1e-14
    assert np.max(np.abs(Cy - Cy.conj().T)) < 1e-14

    Pk_list = []
    for k in range(2 * lmax + 1):
        pref = 4.0 * np.pi / (2 * k + 1)
        Pk = np.zeros((n_ang, n_ang, n_ang, n_ang), dtype=np.complex128)
        for q in range(-k, k + 1):
            Ykq = sph_harm_y(k, q, TH, PH)
            Mq = np.einsum("aij,ij,bij,ij->ab", Y.conj(), Ykq, Y, W)
            Pk += pref * np.einsum("ab,cd->acbd", Mq.conj().T, Mq)
        Pk_mat = Pk.reshape(n_ang * n_ang, n_ang * n_ang)
        assert np.max(np.abs(Pk_mat - Pk_mat.conj().T)) < 1e-13
        Pk_list.append(Pk_mat)
    return states, X_hat, Y_hat, Cx, Cy, Pk_list


def build_radial_ops(Nr, dr, Z):
    r = (np.arange(Nr) + 1.0) * dr
    inv_h2 = 1.0 / (dr * dr)

    def make_T_rad(l):
        D2 = np.zeros((Nr, Nr))
        M2 = np.zeros((Nr, Nr))
        for i in range(Nr):
            D2[i, i] = -2.0 * inv_h2
            M2[i, i] = -10.0 / 6.0
            if i > 0:
                D2[i, i - 1] = inv_h2
                M2[i, i - 1] = -1.0 / 6.0
            if i + 1 < Nr:
                D2[i, i + 1] = inv_h2
                M2[i, i + 1] = -1.0 / 6.0
        if l == 0 and Z > 0.0:
            Zh = Z * dr
            D2[0, 0] = -2.0 * inv_h2 * (1.0 - Zh / (12.0 - 10.0 * Zh))
            M2[0, 0] = -2.0 * (1.0 + (dr * dr / 12.0) * D2[0, 0])
        return np.linalg.solve(M2, D2)

    y_c = math.sqrt(3.0) - 2.0
    M1 = np.zeros((Nr, Nr))
    D1 = np.zeros((Nr, Nr))
    inv_2h = 0.5 / dr
    for i in range(Nr):
        M1[i, i] = (4.0 + y_c) / 6.0 if (i == 0 or i == Nr - 1) else 4.0 / 6.0
        if i > 0:
            M1[i, i - 1] = 1.0 / 6.0
            D1[i, i - 1] = -inv_2h
        if i + 1 < Nr:
            M1[i, i + 1] = 1.0 / 6.0
            D1[i, i + 1] = +inv_2h
    D1[0, 0] = y_c * inv_2h
    D1[Nr - 1, Nr - 1] = -y_c * inv_2h
    D_rad = np.linalg.solve(M1, D1)
    assert np.max(np.abs(D_rad + D_rad.T)) < 1e-14
    return r, make_T_rad, D_rad


def eval_vecpot_field(t, E0, omega, eps, n_cycles, cep=0.0):
    Tp = n_cycles * (2.0 * math.pi / omega)
    if t < 0.0 or t > Tp:
        return 0.0, 0.0, 0.0, 0.0
    phi_env = math.pi * t / Tp
    s = math.sin(phi_env)
    env = s * s
    denv = (math.pi / Tp) * math.sin(2.0 * phi_env)
    A0 = E0 / omega
    inv_n = 1.0 / math.sqrt(1.0 + eps * eps)
    ph = omega * t + cep
    s1, c1 = math.sin(ph), math.cos(ph)
    ax = -A0 * inv_n * env * s1
    ay = +A0 * inv_n * eps * env * c1
    ex = +A0 * inv_n * (denv * s1 + omega * env * c1)
    ey = -A0 * inv_n * eps * (denv * c1 - omega * env * s1)
    return ax, ay, ex, ey


def build_1e_operators(states, X_hat, Y_hat, Cx, Cy, r, make_T_rad, D_rad, Z):
    n_ang = len(states)
    Nr = len(r)
    N1 = n_ang * Nr
    H1 = np.zeros((N1, N1), dtype=np.complex128)
    for a, (l, m) in enumerate(states):
        sl = slice(a * Nr, (a + 1) * Nr)
        H1[sl, sl] = make_T_rad(l) + np.diag(-Z / r + 0.5 * l * (l + 1.0) / (r * r))
    inv_r = np.diag(1.0 / r)
    Px = -1j * np.kron(X_hat, D_rad) + np.kron(Cx, inv_r)
    Py = -1j * np.kron(Y_hat, D_rad) + np.kron(Cy, inv_r)
    DipX = np.kron(X_hat, np.diag(r))
    DipY = np.kron(Y_hat, np.diag(r))
    AccX = np.kron(X_hat, np.diag(-Z / (r * r)))
    AccY = np.kron(Y_hat, np.diag(-Z / (r * r)))
    return H1, Px, Py, DipX, DipY, AccX, AccY


def compute_observables(psi_mat, DipX, DipY, AccX, AccY, ex, ey):
    dx = 2.0 * np.real(np.vdot(psi_mat, DipX @ psi_mat))
    dy = 2.0 * np.real(np.vdot(psi_mat, DipY @ psi_mat))
    ax = 2.0 * np.real(np.vdot(psi_mat, AccX @ psi_mat)) - 2.0 * ex
    ay = 2.0 * np.real(np.vdot(psi_mat, AccY @ psi_mat)) - 2.0 * ey
    return float(dx), float(dy), float(ax), float(ay)


def run_independent_rk4_vs_cpp(lmax, Nr=10, dr=0.40, Z=2.0, eps=0.35, omega=0.45, E0=0.40,
                               n_cycles=1.5, dt_cpp=0.002, dt_rk4=0.001, t_total=1.6, cep=0.25, vee_scale=1.0):
    t0 = time.time()
    states, X_hat, Y_hat, Cx, Cy, Pk_list = build_angular_quadrature(lmax)
    n_ang = len(states)
    N1 = n_ang * Nr
    N2 = N1 * N1
    print(f"\n=== [Independent Uncoupled RK4 vs C++ Strang] lmax={lmax}, Lmax={2*lmax} (k=0..{2*lmax}), Nr={Nr}, dim={N2}, V_ee={vee_scale}, eps={eps}, E0={E0} ===")

    r, make_T_rad, D_rad = build_radial_ops(Nr, dr, Z)
    H1, Px, Py, DipX, DipY, AccX, AccY = build_1e_operators(states, X_hat, Y_hat, Cx, Cy, r, make_T_rad, D_rad, Z)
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

    # Exact ground state via Lanczos on full uncoupled H0
    H0_op = LinearOperator((N2, N2), matvec=lambda v: apply_H_mat(v.reshape(N1, N1), 0.0, 0.0).ravel(), dtype=np.complex128)
    evals, evecs = eigsh(H0_op, k=1, which="SA", tol=1e-14)
    E0_ref = float(np.real(evals[0]))
    pm = evecs[:, 0].astype(np.complex128).reshape(N1, N1)
    pm = 0.5 * (pm + pm.T)
    pm /= np.linalg.norm(pm)

    # Check z-parity-ALLOWED UNNATURAL PARITY state:
    # l1=1, l2=1, L=1, M_L=0 -> (-1)^{l1+l2+M_L} = +1 (ALLOWED!), (-1)^{l1+l2+L} = -1 (UNNATURAL PARITY!)
    # |l1=1,l2=1; L=1, M_L=0> = (|1,+1; 1,-1> - |1,-1; 1,+1>) / sqrt(2)
    idx_1p = states.index((1, 1))
    idx_1m = states.index((1, -1))
    idx_10 = states.index((1, 0))
    max_unnat_2p2 = 0.0
    max_unnat_total = 0.0
    max_zpar_forbid = 0.0

    # Precompute projector onto ALL z-parity-even unnatural-parity states?
    # Note: unnatural parity has spatial parity (-1)^(l1+l2+L) = -1.
    # For l1=1, l2=1: L=1, M_L=0 is 2p^2 ^1P^e: (|1,+1;1,-1> - |1,-1;1,+1>)/sqrt(2).
    # For lmax>=2, (l1=1,l2=2; L=2, M_L=+1) = (sqrt(2)|1,1;2,0> - sqrt(3)|1,0;2,1> + |1,-1;2,2>)/sqrt(6) ...
    # Even cleaner: exact spatial inversion P_inv|l1,m1;l2,m2> = (-1)^(l1+l2)|l1,m1;l2,m2>,
    # and we report 2p^2 ^1P^e (L=1, M_L=0) explicitly plus total L=2,M_L=+-1 unnatural parity if lmax>=2.
    steps_cpp = int(round(t_total / dt_cpp))
    sample_dt = 0.10
    sample_every_cpp = int(round(sample_dt / dt_cpp))
    sub = int(round(dt_cpp / dt_rk4))
    assert abs(sub * dt_rk4 - dt_cpp) < 1e-12

    py_trace = []
    for sc in range(steps_cpp + 1):
        t = sc * dt_cpp
        if sc % sample_every_cpp == 0:
            _, _, ex, ey = eval_vecpot_field(t, E0, omega, eps, n_cycles, cep)
            dx, dy, ax, ay = compute_observables(pm, DipX, DipY, AccX, AccY, ex, ey)
            # 1) ALLOWED unnatural-parity 2p^2 (^1P^e, L=1, M_L=0; L+M_L=1 odd):
            bpm = pm[idx_1p*Nr:(idx_1p+1)*Nr, idx_1m*Nr:(idx_1m+1)*Nr]
            bmp = pm[idx_1m*Nr:(idx_1m+1)*Nr, idx_1p*Nr:(idx_1p+1)*Nr]
            p_2p2 = float(np.sum(np.abs((bpm - bmp) / math.sqrt(2.0)) ** 2))
            max_unnat_2p2 = max(max_unnat_2p2, p_2p2)
            # 2) ALLOWED unnatural-parity 1s/p/d check: for lmax>=2 check (l1=1,l2=2,L=2,M_L=1; L+M_L=3 odd):
            p_unnat = p_2p2
            if lmax >= 2:
                i1p, i10, i1m = states.index((1, 1)), states.index((1, 0)), states.index((1, -1))
                i22, i21, i20 = states.index((2, 2)), states.index((2, 1)), states.index((2, 0))
                # CG <1,m1; 2,m2 | 2, +1>: m1=+1,m2=0: +sqrt(1/2); m1=0,m2=+1: -sqrt(1/6); m1=-1,m2=+2: -sqrt(1/3)
                # (check: 1/2 + 1/6 + 1/3 = 1; orthogonality with L=1,3)
                blk = (math.sqrt(0.5) * pm[i1p*Nr:(i1p+1)*Nr, i20*Nr:(i20+1)*Nr]
                       - math.sqrt(1.0/6.0) * pm[i10*Nr:(i10+1)*Nr, i21*Nr:(i21+1)*Nr]
                       - math.sqrt(1.0/3.0) * pm[i1m*Nr:(i1m+1)*Nr, i22*Nr:(i22+1)*Nr])
                # factor 2 for (1,2) + (2,1) symmetric exchange + factor 2 for M_L=-1
                p_unnat += 4.0 * float(np.sum(np.abs(blk) ** 2))
            max_unnat_total = max(max_unnat_total, p_unnat)
            # 3) FORBIDDEN z-parity (-1) state |1,+1; 1,0> (must stay ~0!):
            b10 = pm[idx_1p*Nr:(idx_1p+1)*Nr, idx_10*Nr:(idx_10+1)*Nr]
            max_zpar_forbid = max(max_zpar_forbid, float(np.sum(np.abs(b10) ** 2)))
            py_trace.append((t, dx, dy, ax, ay))
        if sc == steps_cpp:
            break
        for j in range(sub):
            tj = t + j * dt_rk4
            ax0, ay0, _, _ = eval_vecpot_field(tj, E0, omega, eps, n_cycles, cep)
            axm, aym, _, _ = eval_vecpot_field(tj + 0.5 * dt_rk4, E0, omega, eps, n_cycles, cep)
            ax1, ay1, _, _ = eval_vecpot_field(tj + dt_rk4, E0, omega, eps, n_cycles, cep)
            k1 = -1j * apply_H_mat(pm, ax0, ay0)
            k2 = -1j * apply_H_mat(pm + 0.5 * dt_rk4 * k1, axm, aym)
            k3 = -1j * apply_H_mat(pm + 0.5 * dt_rk4 * k2, axm, aym)
            k4 = -1j * apply_H_mat(pm + dt_rk4 * k3, ax1, ay1)
            pm = pm + (dt_rk4 / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    norm_drift_rk4 = abs(np.linalg.norm(pm) ** 2 - 1.0)
    print(f"  Indep. Python RK4 done in {time.time()-t0:.2f}s | norm_drift={norm_drift_rk4:.2e}")
    print(f"  Unnatural-parity ALLOWED 2p^2(L=1,M=0) max={max_unnat_2p2:.4e} | tracked unnatural max={max_unnat_total:.4e} | z-parity FORBIDDEN max={max_zpar_forbid:.2e}")

    # Run production C++ solver with tight imag-dt=0.002 so ground state has <1e-8 error!
    with tempfile.TemporaryDirectory() as tmp:
        csv_cpp = os.path.join(tmp, "cpp.csv")
        cmd = [
            BIN, "--gauge", "velocity", "--pol-mode", "ellip_xy",
            "--Nr", str(Nr), "--dr", str(dr), "--Z", str(Z), "--S", "0",
            "--lmax", str(lmax), "--Lmax", str(2 * lmax),
            "--vee-scale", str(vee_scale),
            "--omega", str(omega), "--E0", str(E0),
            "--ellipticity", str(eps), "--cycles", str(n_cycles), "--cep", str(cep),
            "--dt", str(dt_cpp), "--steps", str(steps_cpp),
            "--imag-steps", "5000", "--imag-dt", "0.002",
            "--sample-every", str(sample_every_cpp), "--ent-every", "0", "--vn-every", "0",
            "--threads", "4", "--trace-csv", csv_cpp,
        ]
        p = subprocess.run(cmd, capture_output=True, text=True, check=True)
        res_cpp = json.loads(p.stdout)
        with open(csv_cpp) as f:
            cpp_rows = [{k: float(v) for k, v in row.items()} for row in csv.DictReader(f)]

    E0_cpp = res_cpp["imag_final_energy"]
    dE0 = abs(E0_cpp - E0_ref)
    assert len(cpp_rows) == len(py_trace)
    sig_dx = max(abs(x[1]) for x in py_trace)
    sig_dy = max(abs(x[2]) for x in py_trace)
    sig_ax = max(abs(x[3]) for x in py_trace)
    sig_ay = max(abs(x[4]) for x in py_trace)

    err_dx = max(abs(c["dip_x"] - p[1]) for c, p in zip(cpp_rows, py_trace))
    err_dy = max(abs(c["dip_y"] - p[2]) for c, p in zip(cpp_rows, py_trace))
    err_ax = max(abs(c["acc_x"] - p[3]) for c, p in zip(cpp_rows, py_trace))
    err_ay = max(abs(c["acc_y"] - p[4]) for c, p in zip(cpp_rows, py_trace))

    print(f"  [COMPARE C++ vs Indep. Python RK4 (dt_cpp={dt_cpp}, dt_rk4={dt_rk4})]")
    print(f"    E0_py  = {E0_ref:.12f} | E0_cpp  = {E0_cpp:.12f} | |dE0|   = {dE0:.3e}")
    print(f"    dip_x  : max|err|={err_dx:.3e} (rel={err_dx/sig_dx:.3e}, sig={sig_dx:.3e})")
    print(f"    dip_y  : max|err|={err_dy:.3e} (rel={err_dy/sig_dy:.3e}, sig={sig_dy:.3e})")
    print(f"    acc_x  : max|err|={err_ax:.3e} (rel={err_ax/sig_ax:.3e}, sig={sig_ax:.3e})")
    print(f"    acc_y  : max|err|={err_ay:.3e} (rel={err_ay/sig_ay:.3e}, sig={sig_ay:.3e})")
    return {
        "lmax": lmax, "n_chan_cpp": res_cpp["n_chan"], "dim_py": N2,
        "dE0": dE0, "rel_dx": err_dx / sig_dx, "rel_dy": err_dy / sig_dy,
        "rel_ax": err_ax / sig_ax, "rel_ay": err_ay / sig_ay,
        "max_unnat_2p2": max_unnat_2p2, "max_unnat_total": max_unnat_total, "max_zpar_forbid": max_zpar_forbid,
    }


if __name__ == "__main__":
    # 1. lmax=1 (k=0..2, Lmax=2) with FULL V_ee=1, eps=0.35
    r1 = run_independent_rk4_vs_cpp(lmax=1, dt_cpp=0.002, dt_rk4=0.0005, t_total=2.0)
    # 2. lmax=2 (k=0..4, Lmax=4, all d-wave & unnatural parity channels!) with FULL V_ee=1, eps=0.35
    r2 = run_independent_rk4_vs_cpp(lmax=2, dt_cpp=0.002, dt_rk4=0.0005, t_total=1.5)
    print("\n=== LAYER 1 FINAL VERDICT ===")
    print(json.dumps({"lmax1_full_vee1_eps035": r1, "lmax2_full_vee1_eps035": r2}, indent=2))
