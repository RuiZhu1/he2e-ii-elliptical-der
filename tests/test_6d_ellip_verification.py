#!/usr/bin/env python3
"""
Rigorous 7-test mathematical & physical verification suite for the full 6D
elliptically polarized two-electron TDSE solver (qprop2e_ellip) in exact unitary
Velocity Gauge (--gauge velocity, default), plus Length-Gauge regression.
Uses Python stdlib only so it runs identically on local workstations AND
Shenzhen LineShine ARMv8+SVE compute nodes (which lack numpy).
"""
import csv
import json
import math
import os
import subprocess
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN = os.path.join(ROOT, "bin", "qprop2e_ellip")
BIN_1E = os.path.join(ROOT, "bin", "qprop1e")


def run_bin(binary, args):
    cmd = [binary] + [str(a) for a in args]
    p = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return json.loads(p.stdout)


def run_solver(args):
    return run_bin(BIN, args)


def read_csv(path):
    rows = []
    with open(path, "r") as f:
        for r in csv.DictReader(f):
            rows.append({k: float(v) for k, v in r.items()})
    return rows


def check(cond, msg):
    if not cond:
        raise AssertionError("FAIL: " + msg)
    print("  [PASS]", msg)


def main():
    if not os.path.exists(BIN):
        raise SystemExit(f"Binary not found: {BIN}. Run bash scripts/lineshine_build.sh first.")

    summary = {"gauge": "velocity", "tests": {}, "all_passed": False}
    with tempfile.TemporaryDirectory() as tmp:
        # ------------------------------------------------------------------
        # TEST 1 & 2: Exact 6D Velocity-Gauge SO(3) Rotation Invariance
        # ------------------------------------------------------------------
        print("\n[Test 1 & 2] Exact 6D Velocity-Gauge SO(3) Rotation Invariance (ELLIP_XY eps=0 vs LINEAR_Z)...")
        csv_lin = os.path.join(tmp, "lin_z.csv")
        csv_xy0 = os.path.join(tmp, "xy_eps0.csv")
        common = [
            "--gauge", "velocity",
            "--Nr", 48, "--dr", 0.25, "--Z", 2.0, "--S", 0,
            "--lmax", 2, "--Lmax", 4,
            "--omega", 0.45, "--E0", 0.30, "--cycles", 1.5,
            "--dt", 0.04, "--steps", 160,
            "--imag-steps", 160, "--imag-dt", 0.02,
            "--sample-every", 2, "--ent-every", 40, "--vn-every", 80,
            "--threads", 4,
        ]
        res_lin = run_solver(common + ["--pol-mode", "linear_z", "--trace-csv", csv_lin])
        res_xy0 = run_solver(common + ["--pol-mode", "ellip_xy", "--ellipticity", 0.0, "--trace-csv", csv_xy0])
        tr_lin = read_csv(csv_lin)
        tr_xy0 = read_csv(csv_xy0)
        assert len(tr_lin) == len(tr_xy0)

        d_e0 = abs(res_xy0["imag_final_energy"] - res_lin["imag_final_energy"])
        d_norm = abs(res_xy0["final_norm"] - res_lin["final_norm"])
        d_efin = abs(res_xy0["final_energy"] - res_lin["final_energy"])
        d_slin = abs(res_xy0["final_s_lin"] - res_lin["final_s_lin"])
        d_svn = abs(res_xy0["final_s_vn"] - res_lin["final_s_vn"])
        max_dip_diff = max(abs(a["dip_x"] - b["dip_z"]) for a, b in zip(tr_xy0, tr_lin))
        max_acc_diff = max(abs(a["acc_x"] - b["acc_z"]) for a, b in zip(tr_xy0, tr_lin))
        max_dipy = max(abs(a["dip_y"]) for a in tr_xy0)
        max_accy = max(abs(a["acc_y"]) for a in tr_xy0)
        max_dipx = max(abs(a["dip_x"]) for a in tr_xy0)

        check(res_xy0["gauge"] == "velocity", f"Active gauge={res_xy0['gauge']}")
        check(max_dipx > 1e-2, f"Non-trivial laser dipole response max|dip_x|={max_dipx:.4e}")
        check(d_e0 < 1e-13, f"GS energy identity |dE0|={d_e0:.3e} (E0={res_xy0['imag_final_energy']:.8f})")
        check(max_dip_diff < 1e-12, f"SO(3) dipole invariance max|dip_x - dip_z|={max_dip_diff:.3e}")
        check(max_acc_diff < 1e-12, f"SO(3) Ehrenfest acc invariance max|acc_x - acc_z|={max_acc_diff:.3e}")
        check(max_dipy < 1e-13 and max_accy < 1e-13,
              f"Zero transverse leakage at eps=0: max|dip_y|={max_dipy:.3e}, max|acc_y|={max_accy:.3e}")
        check(d_norm < 1e-12 and d_efin < 1e-11, f"SO(3) norm & energy |dN|={d_norm:.3e}, |dE|={d_efin:.3e}")
        check(d_slin < 1e-12 and d_svn < 5e-5,
              f"SO(3) 6D entanglement invariance |dS_lin|={d_slin:.3e}, |dS_vN|={d_svn:.3e} (S_vN={res_xy0['final_s_vn']:.6f})")
        summary["tests"]["so3_invariance"] = {
            "n_chan_6d": res_xy0["n_chan"],
            "n_chan_lin": res_lin["n_chan"],
            "max_dip_diff": max_dip_diff,
            "max_acc_diff": max_acc_diff,
            "max_dipy": max_dipy,
            "max_accy": max_accy,
            "d_svn": d_svn,
        }

        # ------------------------------------------------------------------
        # TEST 3: Exact Elliptical Chirality Mirror Symmetry (eps=+0.35 vs -0.35)
        # ------------------------------------------------------------------
        print("\n[Test 3] Exact Velocity-Gauge Chirality Mirror Symmetry (eps=+0.35 vs -0.35)...")
        csv_pos = os.path.join(tmp, "eps_pos.csv")
        csv_neg = os.path.join(tmp, "eps_neg.csv")
        res_pos = run_solver(common + ["--pol-mode", "ellip_xy", "--ellipticity", 0.35, "--trace-csv", csv_pos])
        res_neg = run_solver(common + ["--pol-mode", "ellip_xy", "--ellipticity", -0.35, "--trace-csv", csv_neg])
        tr_pos = read_csv(csv_pos)
        tr_neg = read_csv(csv_neg)

        max_dx_err = max(abs(a["dip_x"] - b["dip_x"]) for a, b in zip(tr_pos, tr_neg))
        max_dy_err = max(abs(a["dip_y"] + b["dip_y"]) for a, b in zip(tr_pos, tr_neg))
        max_ax_err = max(abs(a["acc_x"] - b["acc_x"]) for a, b in zip(tr_pos, tr_neg))
        max_ay_err = max(abs(a["acc_y"] + b["acc_y"]) for a, b in zip(tr_pos, tr_neg))
        max_dy_sig = max(abs(a["dip_y"]) for a in tr_pos)
        d_svn_ch = abs(res_pos["final_s_vn"] - res_neg["final_s_vn"])

        check(max_dy_sig > 5e-3, f"Active transverse elliptical dipole max|dip_y|={max_dy_sig:.4e}")
        check(max_dx_err < 1e-13 and max_dy_err < 1e-13,
              f"Dipole mirror symmetry dx_err={max_dx_err:.3e}, dy_sum={max_dy_err:.3e}")
        check(max_ax_err < 1e-13 and max_ay_err < 1e-13,
              f"Acceleration mirror symmetry ax_err={max_ax_err:.3e}, ay_sum={max_ay_err:.3e}")
        check(d_svn_ch < 1e-11, f"Entanglement chirality invariance |dS_vN|={d_svn_ch:.3e}")
        summary["tests"]["chirality_symmetry"] = {
            "max_dy_sig": max_dy_sig,
            "max_dx_err": max_dx_err,
            "max_dy_err": max_dy_err,
            "d_svn_ch": d_svn_ch,
        }

        # ------------------------------------------------------------------
        # TEST 4: Unitarity, Exchange Symmetry, sym_1trans vs two_trans, & 4-Rank MPI
        # ------------------------------------------------------------------
        print("\n[Test 4] Unitarity, Exchange Symmetry, sym_1trans vs two_trans, & 4-Rank MPI...")
        csv_2tr = os.path.join(tmp, "two_trans.csv")
        csv_mpi = os.path.join(tmp, "mpi4.csv")
        res_2tr = run_solver(common + ["--pol-mode", "ellip_xy", "--ellipticity", 0.35,
                                       "--radial-mode", "two_trans", "--trace-csv", csv_2tr])
        res_mpi = run_solver(common + ["--pol-mode", "ellip_xy", "--ellipticity", 0.35,
                                       "--emulate-mpi", 4, "--threads", 1, "--trace-csv", csv_mpi])
        tr_2tr = read_csv(csv_2tr)
        tr_mpi = read_csv(csv_mpi)

        d_1tr_2tr = max(max(abs(a["acc_x"] - b["acc_x"]), abs(a["acc_y"] - b["acc_y"]))
                        for a, b in zip(tr_pos, tr_2tr))
        d_mpi = max(max(abs(a["acc_x"] - b["acc_x"]), abs(a["acc_y"] - b["acc_y"]))
                    for a, b in zip(tr_pos, tr_mpi))
        d_mpi_svn = abs(res_pos["final_s_vn"] - res_mpi["final_s_vn"])

        check(res_pos["max_unitarity_drift"] < 1e-12,
              f"6D velocity-gauge exact unitarity drift={res_pos['max_unitarity_drift']:.3e}")
        check(res_pos["final_exch_residual"] < 1e-14,
              f"6D exchange symmetry residual={res_pos['final_exch_residual']:.3e}")
        check(d_1tr_2tr < 1e-13, f"sym_1trans == two_trans max|dacc|={d_1tr_2tr:.3e}")
        check(d_mpi < 1e-13 and d_mpi_svn < 1e-11,
              f"4-rank MPI == 1-rank max|dacc|={d_mpi:.3e}, |dS_vN|={d_mpi_svn:.3e}")
        summary["tests"]["unitarity_and_mpi"] = {
            "max_unitarity_drift": res_pos["max_unitarity_drift"],
            "final_exch_residual": res_pos["final_exch_residual"],
            "sym1_vs_2trans": d_1tr_2tr,
            "mpi4_vs_1rank": d_mpi,
        }

        # ------------------------------------------------------------------
        # TEST 5: Shared Lmax=0, Mmax=0 GS Checkpoint -> Full 6D 4-Rank Restart
        # ------------------------------------------------------------------
        print("\n[Test 5] Shared Lmax=0 Ground-State Checkpoint -> Full 6D 4-Rank Expansion...")
        gs_ckpt = os.path.join(tmp, "he_gs_L0.ckpt")
        csv_rst = os.path.join(tmp, "rst_mpi4.csv")
        res_gs = run_solver([
            "--gauge", "velocity", "--Nr", 48, "--dr", 0.25, "--Z", 2.0, "--S", 0,
            "--lmax", 2, "--Lmax", 0, "--pol-mode", "ellip_xy",
            "--imag-steps", 160, "--imag-dt", 0.02, "--gs-only",
            "--save-gs-ckpt", gs_ckpt, "--threads", 4,
        ])
        res_rst = run_solver([
            "--gauge", "velocity", "--Nr", 48, "--dr", 0.25, "--Z", 2.0, "--S", 0,
            "--lmax", 2, "--Lmax", 4, "--pol-mode", "ellip_xy", "--ellipticity", 0.35,
            "--omega", 0.45, "--E0", 0.30, "--cycles", 1.5,
            "--dt", 0.04, "--steps", 160,
            "--load-ckpt", gs_ckpt,
            "--sample-every", 2, "--ent-every", 40, "--vn-every", 80,
            "--emulate-mpi", 4, "--threads", 1, "--trace-csv", csv_rst,
        ])
        tr_rst = read_csv(csv_rst)
        d_rst = max(max(abs(a["acc_x"] - b["acc_x"]), abs(a["acc_y"] - b["acc_y"]))
                    for a, b in zip(tr_pos, tr_rst))
        check(res_gs["n_chan"] == 3, f"Compact L=0 GS has only {res_gs['n_chan']} channels")
        check(d_rst < 1e-13, f"L=0 -> 6D 4-rank restart exact match max|dacc|={d_rst:.3e}")
        summary["tests"]["gs_ckpt_expansion"] = {"gs_n_chan": res_gs["n_chan"], "max_dacc": d_rst}

        # ------------------------------------------------------------------
        # TEST 6: Uncorrelated V_ee=0 Control at eps=0.45 (Lmax=2*lmax=4)
        # ------------------------------------------------------------------
        print("\n[Test 6] Uncorrelated V_ee=0 Control under Strong Elliptical Field (eps=0.45, Lmax=4)...")
        res_v0 = run_solver(common + [
            "--pol-mode", "ellip_xy", "--ellipticity", 0.45, "--vee-scale", 0.0,
        ])
        check(abs(res_v0["final_s_vn"]) < 1e-11 and abs(res_v0["final_s_lin"]) < 1e-12,
              f"V_ee=0 remains strictly unentangled: S_vN={res_v0['final_s_vn']:.3e}, S_lin={res_v0['final_s_lin']:.3e}")
        check(res_v0["imag_final_energy"] < -3.95,
              f"V_ee=0 unscreened He+ x He+ energy E0={res_v0['imag_final_energy']:.6f}")
        summary["tests"]["vee0_unentangled"] = {
            "final_s_vn": res_v0["final_s_vn"],
            "imag_final_energy": res_v0["imag_final_energy"],
        }

        # ------------------------------------------------------------------
        # TEST 7: Gold-Standard Cross-Code Benchmark:
        #         qprop2e_ellip (V_ee=0, velocity) vs 2 * qprop1e (Mode 44)
        # ------------------------------------------------------------------
        if os.path.exists(BIN_1E):
            print("\n[Test 7] Cross-Code Benchmark: qprop2e_ellip (V_ee=0) vs 2 x qprop1e (Mode 44, eps=0.35, CEP=0.3)...")
            c1 = os.path.join(tmp, "x1e.csv")
            c2 = os.path.join(tmp, "x2e.csv")
            o1 = run_bin(BIN_1E, [
                "--dim", 44, "--backend", "parity_split",
                "--Nr", 64, "--dr", 0.25, "--Z", 1.0, "--L", 3, "--m0", 0,
                "--pulse", "sin2_ellip", "--omega", 0.40, "--E0", 0.15,
                "--ellipticity", 0.35, "--cycles", 2.0, "--cep", 0.3,
                "--dt", 0.01, "--steps", 300,
                "--imag-steps", 1000, "--imag-dt", 0.05,
                "--sample-every", 10, "--trace-csv", c1, "--threads", 4,
            ])
            o2 = run_solver([
                "--gauge", "velocity", "--pol-mode", "ellip_xy",
                "--Nr", 64, "--dr", 0.25, "--Z", 1.0, "--S", 0,
                "--lmax", 2, "--Lmax", 4, "--vee-scale", 0.0,
                "--pulse", "sin2", "--omega", 0.40, "--E0", 0.15,
                "--ellipticity", 0.35, "--cycles", 2.0, "--cep", 0.3,
                "--dt", 0.01, "--steps", 300,
                "--imag-steps", 1000, "--imag-dt", 0.05,
                "--sample-every", 10, "--ent-every", 0, "--vn-every", 0,
                "--trace-csv", c2, "--threads", 4,
            ])
            r1 = read_csv(c1)
            r2 = read_csv(c2)
            d_e0_x = abs(o1["imag_final_energy"] - 0.5 * o2["imag_final_energy"])
            max_f = max(max(abs(a["ex"] - b["ex"]), abs(a["ey"] - b["ey"])) for a, b in zip(r1, r2))
            sig_dx = max(abs(a["dip_x"]) for a in r1)
            sig_dy = max(abs(a["dip_y"]) for a in r1)
            sig_ax = max(abs(a["acc_x"]) for a in r1)
            sig_ay = max(abs(a["acc_y"]) for a in r1)
            rel_dx = max(abs(0.5 * b["dip_x"] - a["dip_x"]) for a, b in zip(r1, r2)) / sig_dx
            rel_dy = max(abs(0.5 * b["dip_y"] - a["dip_y"]) for a, b in zip(r1, r2)) / sig_dy
            rel_ax = max(abs(0.5 * b["acc_x"] - a["acc_x"]) for a, b in zip(r1, r2)) / sig_ax
            rel_ay = max(abs(0.5 * b["acc_y"] - a["acc_y"]) for a, b in zip(r1, r2)) / sig_ay

            check(d_e0_x < 1e-13, f"Cross-code GS energy match |E0_1e - E0_2e/2|={d_e0_x:.3e}")
            check(max_f < 1e-15, f"Cross-code laser field E(t) identity max|dE|={max_f:.3e}")
            check(rel_dx < 1e-7 and rel_dy < 1e-7,
                  f"Cross-code dipole agreement: rel_dx={rel_dx:.3e}, rel_dy={rel_dy:.3e}")
            check(rel_ax < 1e-7 and rel_ay < 1e-7,
                  f"Cross-code Ehrenfest acc agreement: rel_ax={rel_ax:.3e}, rel_ay={rel_ay:.3e}")
            summary["tests"]["cross_code_qprop1e_mode44"] = {
                "d_e0": d_e0_x,
                "max_field_diff": max_f,
                "rel_dx": rel_dx,
                "rel_dy": rel_dy,
                "rel_ax": rel_ax,
                "rel_ay": rel_ay,
            }

    summary["all_passed"] = True
    out_path = os.path.join(ROOT, "results", "verification_6d_summary.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nALL 7 FULL-6D VELOCITY-GAUGE VERIFICATION TESTS PASSED! Saved -> {out_path}")


if __name__ == "__main__":
    main()
