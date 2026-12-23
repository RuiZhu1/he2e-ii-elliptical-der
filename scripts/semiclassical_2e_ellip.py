#!/usr/bin/env python3
"""
First-principles 2D Elliptically Polarized Semiclassical Model for 1e SER and 2e DER
(Case I: same-half-cycle & Case II: opposite-half-cycle, with and without mutual Coulomb V_ee).

Laser field (constant peak intensity I = E0^2, matching Antoine et al. PRA 53, 1725 (1996)
and qprop2e_ellip):
    E_x(t) = (E0 / sqrt(1 + eps^2)) * cos(omega * t)
    E_y(t) = (E0 * eps / sqrt(1 + eps^2)) * sin(omega * t)
"""
import json
import math
import os
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HA_EV = 27.211386245988
IP1_AU = 0.90357   # He first ionization potential (24.587 eV)
IP2_AU = 2.00000   # He+ second ionization potential (54.423 eV)
I0_AU = IP1_AU + IP2_AU  # 79.01 eV


def field_xy(t, E0, omega, eps):
    s = E0 / math.sqrt(1.0 + eps * eps)
    return s * math.cos(omega * t), s * eps * math.sin(omega * t)


def analytic_1e_return(phi0, omega, E0, eps):
    """Exact 1e trajectory born at phase phi0 = omega*t0 with x(t0)=y(t0)=vx(t0)=0.
    Finds first return phase phi_r > phi0 where x(phi_r)=0, and required vy0 for y(phi_r)=0."""
    # x(phi) = (Ex0/omega^2) * [cos(phi) - cos(phi0) + (phi - phi0)*sin(phi0)]
    # Return condition (independent of Ex0): f(phi) = cos(phi) - cos(phi0) + (phi - phi0)*sin(phi0) = 0
    s0 = math.sin(phi0)
    c0 = math.cos(phi0)
    if s0 <= 1e-4:
        return None
    # Bracket root in (phi0 + 0.05, phi0 + 2*pi)
    phis = np.linspace(phi0 + 0.05, phi0 + 2.0 * math.pi, 400)
    vals = np.cos(phis) - c0 + (phis - phi0) * s0
    idx = np.where(vals[:-1] * vals[1:] <= 0.0)[0]
    if len(idx) == 0:
        return None
    a, b = float(phis[idx[0]]), float(phis[idx[0] + 1])
    for _ in range(50):
        m = 0.5 * (a + b)
        fa = math.cos(a) - c0 + (a - phi0) * s0
        fm = math.cos(m) - c0 + (m - phi0) * s0
        if fa * fm <= 0.0:
            b = m
        else:
            a = m
    phi_r = 0.5 * (a + b)
    dphi = phi_r - phi0

    s = E0 / math.sqrt(1.0 + eps * eps)
    # vx(phi_r) = -(s/omega) * (sin(phi_r) - sin(phi0))
    vx_r = -(s / omega) * (math.sin(phi_r) - s0)
    # y(phi) with initial vy0:
    #   ddot{y} = -s*eps*sin(omega*t) => vy(phi) = vy0 + (s*eps/omega)*(cos(phi) - cos(phi0))
    #   y(phi) = vy0*(dphi/omega) + (s*eps/omega^2)*[sin(phi) - sin(phi0) - dphi*cos(phi0)]
    # Setting y(phi_r) = 0 gives required initial transverse velocity:
    vy0_req = -(s * eps / omega) * ((math.sin(phi_r) - s0) / dphi - c0)
    vy_r = vy0_req + (s * eps / omega) * (math.cos(phi_r) - c0)
    Ek_au = 0.5 * (vx_r * vx_r + vy_r * vy_r)
    Ex0, Ey0 = field_xy(phi0 / omega, E0, omega, eps)
    Emag0 = math.hypot(Ex0, Ey0)
    return {
        "phi0": phi0,
        "phi_r": phi_r,
        "tau_au": dphi / omega,
        "vy0_req": vy0_req,
        "Ek_au": Ek_au,
        "Ek_eV": Ek_au * HA_EV,
        "E_harm_eV": (IP1_AU + Ek_au) * HA_EV,
        "Emag0": Emag0,
        "adk_trans_weight": math.exp(-math.sqrt(2.0 * IP1_AU) * vy0_req * vy0_req / max(Emag0, 1e-9)),
    }


def rk4_2e_pair(t1, t2, vy1, vy2, t_end, E0, omega, eps, vee_scale=1.0, soft_a=0.8, n_steps=400):
    """Integrate exact 2D Newton equations for two electrons in elliptical field + mutual Coulomb V_ee.
    Electron 1 born at t1, electron 2 born at t2 (t2 >= t1); before t2 electron 2 stays at core."""
    dt = (t_end - t1) / n_steps
    # State: [x1, y1, vx1, vy1, x2, y2, vx2, vy2]
    # Small initial separation along +/-x (tunnel exit r_exit ~ Ip/|E|)
    Ex1, Ey1 = field_xy(t1, E0, omega, eps)
    r_ex1 = min(3.0, IP1_AU / max(math.hypot(Ex1, Ey1), 0.05))
    x1, y1 = -math.copysign(r_ex1, Ex1), 0.0
    vx1, vy1_c = 0.0, vy1
    x2, y2, vx2, vy2_c = 0.0, 0.0, 0.0, 0.0
    e2_free = False

    def deriv(t, st, free2):
        ex, ey = field_xy(t, E0, omega, eps)
        fx1, fy1 = -ex, -ey
        fx2, fy2 = (-ex, -ey) if free2 else (0.0, 0.0)
        if vee_scale > 0.0 and free2:
            dx = st[0] - st[4]
            dy = st[1] - st[5]
            d2 = dx * dx + dy * dy + soft_a * soft_a
            inv_d3 = vee_scale / (d2 * math.sqrt(d2))
            fx1 += dx * inv_d3
            fy1 += dy * inv_d3
            fx2 -= dx * inv_d3
            fy2 -= dy * inv_d3
        return np.array([
            st[2], st[3], fx1, fy1,
            st[6] if free2 else 0.0, st[7] if free2 else 0.0, fx2, fy2
        ])

    st = np.array([x1, y1, vx1, vy1_c, x2, y2, vx2, vy2_c], dtype=float)
    t = t1
    for _ in range(n_steps):
        if not e2_free and t + 0.5 * dt >= t2:
            e2_free = True
            Ex2, Ey2 = field_xy(t2, E0, omega, eps)
            r_ex2 = min(2.5, IP2_AU / max(math.hypot(Ex2, Ey2), 0.05))
            st[4] = -math.copysign(r_ex2, Ex2)
            st[5] = 0.0
            st[6] = 0.0
            st[7] = vy2
        k1 = deriv(t, st, e2_free)
        k2 = deriv(t + 0.5 * dt, st + 0.5 * dt * k1, e2_free)
        k3 = deriv(t + 0.5 * dt, st + 0.5 * dt * k2, e2_free)
        k4 = deriv(t + dt, st + dt * k3, e2_free)
        st = st + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        t += dt
    return st


def solve_2e_der_ellipticity(omega, E0, eps_list):
    """Compute both analytical uncorrelated (V_ee=0) and Coulomb-interacting (V_ee=1)
    Case I & Case II DER ellipticity decay laws and compare against 1e SER."""
    Up_au = E0 * E0 / (4.0 * omega * omega)
    Up_eV = Up_au * HA_EV

    # 1. Exact 1e SER plateau/cutoff ellipticity sweep
    ser_results = []
    # Pick representative cutoff trajectory (phi0 ~ 18 deg = 0.314 rad -> 3.17 Up)
    # and mid-plateau short trajectory (phi0 ~ 0.65 rad -> ~2.0 Up)
    # Case III (one-cycle-staggered 1+3 DER observed by Wang et al. 2026):
    # e1 born near peak 1 returns on its 3rd crossing; e2 born 1 full cycle later returns on its 1st crossing!
    best_c3 = None
    for phi1 in np.linspace(0.05, 0.90, 400):
        s1, c1 = math.sin(phi1), math.cos(phi1)
        phis = np.linspace(phi1 + 0.5, phi1 + 4.0 * math.pi, 2400)
        vals = np.cos(phis) - c1 + (phis - phi1) * s1
        crossings = np.where(vals[:-1] * vals[1:] <= 0.0)[0]
        if len(crossings) < 3:
            continue
        idx = crossings[2]
        a, b = float(phis[idx]), float(phis[idx + 1])
        for _ in range(40):
            m = 0.5 * (a + b)
            if (math.cos(a) - c1 + (a - phi1) * s1) * (math.cos(m) - c1 + (m - phi1) * s1) <= 0.0:
                b = m
            else:
                a = m
        phi_r = 0.5 * (a + b)
        p2_grid = np.linspace(2.0 * math.pi + 0.05, 2.0 * math.pi + 1.10, 200)
        x2_vals = np.cos(phi_r) - np.cos(p2_grid) + (phi_r - p2_grid) * np.sin(p2_grid)
        c3_idx = np.where(x2_vals[:-1] * x2_vals[1:] <= 0.0)[0]
        if len(c3_idx) == 0:
            continue
        aa, bb = float(p2_grid[c3_idx[0]]), float(p2_grid[c3_idx[0] + 1])
        for _ in range(40):
            mm = 0.5 * (aa + bb)
            fa = math.cos(phi_r) - math.cos(aa) + (phi_r - aa) * math.sin(aa)
            fm = math.cos(phi_r) - math.cos(mm) + (phi_r - mm) * math.sin(mm)
            if fa * fm <= 0.0:
                bb = mm
            else:
                aa = mm
        p2 = 0.5 * (aa + bb)
        v1_r = -(E0 / omega) * (math.sin(phi_r) - math.sin(phi1))
        v2_r = -(E0 / omega) * (math.sin(phi_r) - math.sin(p2))
        Ek_tot = 0.5 * (v1_r * v1_r + v2_r * v2_r)
        if best_c3 is None or Ek_tot > best_c3["Ek_au"]:
            best_c3 = {"phi1": float(phi1), "phi2": p2, "phi_r": phi_r, "Ek_au": Ek_tot}

    for eps in eps_list:
        c_cut = analytic_1e_return(0.315, omega, E0, eps)
        c_mid = analytic_1e_return(0.650, omega, E0, eps)
        # Integrate over short trajectories weighted by ADK tunneling rate
        w_tot = 0.0
        w_cut = 0.0
        for phi0 in np.linspace(0.18, 1.15, 80):
            r = analytic_1e_return(float(phi0), omega, E0, eps)
            if r is None:
                continue
            # ADK longitudinal tunneling factor exp(-2*(2*Ip)^(3/2)/(3*|E|))
            adk_lon = math.exp(-2.0 * (2.0 * IP1_AU) ** 1.5 / (3.0 * max(r["Emag0"], 1e-6)))
            # Wavepacket spreading factor ~ tau^(-3)
            w = adk_lon * r["adk_trans_weight"] / (r["tau_au"] ** 3)
            w_tot += w
            if r["Ek_au"] > 2.5 * Up_au / (1.0 + eps * eps):
                w_cut += w
        ser_results.append({
            "eps": eps,
            "ser_cutoff_eV": c_cut["E_harm_eV"],
            "ser_vy0_cut": c_cut["vy0_req"],
            "ser_trans_w_cut": c_cut["adk_trans_weight"],
            "ser_trans_w_mid": c_mid["adk_trans_weight"],
            "ser_int_weight": w_tot,
        })
    ser0_int = ser_results[0]["ser_int_weight"]
    for r in ser_results:
        r["ser_rel_yield"] = r["ser_int_weight"] / max(ser0_int, 1e-300)

    # 2. 2e DER simultaneous-recombination analysis (Case I & Case II)
    # Case I: both born in same half-cycle (phi1 = 0.30, phi2 = 0.34) -> return together at phi_r ~ 4.41 (Ek_tot ~ 4.7-6.3 Up)
    # Case II: born in consecutive half-cycles (phi1 = 0.25, phi2 = pi + 0.55) -> return together at phi_r ~ 2*pi + 0.75 (~5.5 Up)
    der_results = []
    # Find optimal linear-field (eps=0) simultaneous return pairs for Case I and Case II
    # Case I: two electrons born near same peak (phi1, phi2 in (0.15, 0.9)) returning at SAME phi_r
    best_c1 = None
    for phi1 in np.linspace(0.20, 0.50, 30):
        r1 = analytic_1e_return(float(phi1), omega, E0, 0.0)
        if r1 is None:
            continue
        # Match phi2 in same half-cycle with close return phase (identical for Case I symmetric peak: phi2 = phi1)
        Ek_tot = 2.0 * r1["Ek_au"]
        if best_c1 is None or Ek_tot > best_c1["Ek_au"]:
            best_c1 = {"phi1": float(phi1), "phi2": float(phi1) + 0.04, "phi_r": r1["phi_r"], "Ek_au": Ek_tot}

    # Case II (true Wang et al. 2026 opposite-half-cycle DER):
    # e1 born near peak 1 (phi1 in 0.02..0.28) returns on its late return near phi_r ~ 5.5..6.8 rad;
    # e2 born near peak 2 (phi2 in pi+0.05..pi+0.75, |cos(phi2)| > 0.73 so tunneling is strong!) returns at SAME phi_r!
    best_c2 = None
    for phi1 in np.linspace(0.03, 0.26, 80):
        s1, c1 = math.sin(phi1), math.cos(phi1)
        # Find ALL returns of e1 in (phi1 + 0.5, phi1 + 2.5*pi)
        phis = np.linspace(phi1 + 0.5, phi1 + 2.5 * math.pi, 600)
        vals = np.cos(phis) - c1 + (phis - phi1) * s1
        crossings = np.where(vals[:-1] * vals[1:] <= 0.0)[0]
        for idx in crossings:
            a, b = float(phis[idx]), float(phis[idx + 1])
            for _ in range(40):
                m = 0.5 * (a + b)
                if (math.cos(a) - c1 + (a - phi1) * s1) * (math.cos(m) - c1 + (m - phi1) * s1) <= 0.0:
                    b = m
                else:
                    a = m
            phi_r = 0.5 * (a + b)
            if phi_r < math.pi + 1.5 or phi_r > 2.6 * math.pi:
                continue
            # Solve for e2 born near peak 2 (phi2 in [pi+0.08, pi+0.80]) returning at exact same phi_r
            p2_grid = np.linspace(math.pi + 0.08, math.pi + 0.80, 150)
            x2_vals = np.cos(phi_r) - np.cos(p2_grid) + (phi_r - p2_grid) * np.sin(p2_grid)
            c2_idx = np.where(x2_vals[:-1] * x2_vals[1:] <= 0.0)[0]
            if len(c2_idx) == 0:
                continue
            aa, bb = float(p2_grid[c2_idx[0]]), float(p2_grid[c2_idx[0] + 1])
            for _ in range(40):
                mm = 0.5 * (aa + bb)
                fa = math.cos(phi_r) - math.cos(aa) + (phi_r - aa) * math.sin(aa)
                fm = math.cos(phi_r) - math.cos(mm) + (phi_r - mm) * math.sin(mm)
                if fa * fm <= 0.0:
                    bb = mm
                else:
                    aa = mm
            p2 = 0.5 * (aa + bb)
            v1_r = -(E0 / omega) * (math.sin(phi_r) - math.sin(phi1))
            v2_r = -(E0 / omega) * (math.sin(phi_r) - math.sin(p2))
            Ek_tot = 0.5 * (v1_r * v1_r + v2_r * v2_r)
            if best_c2 is None or Ek_tot > best_c2["Ek_au"]:
                best_c2 = {"phi1": float(phi1), "phi2": p2, "phi_r": phi_r, "Ek_au": Ek_tot}

    # Case III (one-cycle-staggered 1+3 DER observed by Wang et al. 2026):
    # e1 born near peak 1 returns on its 3rd crossing; e2 born 1 full cycle later returns on its 1st crossing!
    best_c3 = None
    for phi1 in np.linspace(0.05, 0.90, 400):
        s1, c1 = math.sin(phi1), math.cos(phi1)
        phis = np.linspace(phi1 + 0.5, phi1 + 4.0 * math.pi, 2400)
        vals = np.cos(phis) - c1 + (phis - phi1) * s1
        crossings = np.where(vals[:-1] * vals[1:] <= 0.0)[0]
        if len(crossings) < 3:
            continue
        idx = crossings[2]
        a, b = float(phis[idx]), float(phis[idx + 1])
        for _ in range(40):
            m = 0.5 * (a + b)
            if (math.cos(a) - c1 + (a - phi1) * s1) * (math.cos(m) - c1 + (m - phi1) * s1) <= 0.0:
                b = m
            else:
                a = m
        phi_r = 0.5 * (a + b)
        p2_grid = np.linspace(2.0 * math.pi + 0.05, 2.0 * math.pi + 1.10, 200)
        x2_vals = np.cos(phi_r) - np.cos(p2_grid) + (phi_r - p2_grid) * np.sin(p2_grid)
        c3_idx = np.where(x2_vals[:-1] * x2_vals[1:] <= 0.0)[0]
        if len(c3_idx) == 0:
            continue
        aa, bb = float(p2_grid[c3_idx[0]]), float(p2_grid[c3_idx[0] + 1])
        for _ in range(40):
            mm = 0.5 * (aa + bb)
            fa = math.cos(phi_r) - math.cos(aa) + (phi_r - aa) * math.sin(aa)
            fm = math.cos(phi_r) - math.cos(mm) + (phi_r - mm) * math.sin(mm)
            if fa * fm <= 0.0:
                bb = mm
            else:
                aa = mm
        p2 = 0.5 * (aa + bb)
        v1_r = -(E0 / omega) * (math.sin(phi_r) - math.sin(phi1))
        v2_r = -(E0 / omega) * (math.sin(phi_r) - math.sin(p2))
        Ek_tot = 0.5 * (v1_r * v1_r + v2_r * v2_r)
        if best_c3 is None or Ek_tot > best_c3["Ek_au"]:
            best_c3 = {"phi1": float(phi1), "phi2": p2, "phi_r": phi_r, "Ek_au": Ek_tot}

    for eps in eps_list:
        s = E0 / math.sqrt(1.0 + eps * eps)

        def eval_case(case_dict, use_vee):
            p1, p2, pr = case_dict["phi1"], case_dict["phi2"], case_dict["phi_r"]
            dp1, dp2 = pr - p1, pr - p2
            # Independent-electron required transverse velocities
            vy1_0 = -(s * eps / omega) * ((math.sin(pr) - math.sin(p1)) / dp1 - math.cos(p1))
            vy2_0 = -(s * eps / omega) * ((math.sin(pr) - math.sin(p2)) / dp2 - math.cos(p2))
            Ex1, Ey1 = field_xy(p1 / omega, E0, omega, eps)
            Ex2, Ey2 = field_xy(p2 / omega, E0, omega, eps)
            Em1 = math.hypot(Ex1, Ey1)
            Em2 = math.hypot(Ex2, Ey2)

            vy1_use, vy2_use = vy1_0, vy2_0
            if use_vee and eps > 0.0:
                # 2D Newton shooting: find (vy1, vy2) so BOTH y1(t_r)=0 and y2(t_r)=0 under mutual V_ee!
                t1, t2, tr = p1 / omega, p2 / omega, pr / omega
                for _ in range(5):
                    st0 = rk4_2e_pair(t1, t2, vy1_use, vy2_use, tr, E0, omega, eps, vee_scale=1.0, n_steps=200)
                    f0 = np.array([st0[1], st0[5]])
                    if np.linalg.norm(f0) < 1e-4:
                        break
                    dv = 1e-3
                    st1 = rk4_2e_pair(t1, t2, vy1_use + dv, vy2_use, tr, E0, omega, eps, vee_scale=1.0, n_steps=200)
                    st2 = rk4_2e_pair(t1, t2, vy1_use, vy2_use + dv, tr, E0, omega, eps, vee_scale=1.0, n_steps=200)
                    J = np.column_stack([
                        (np.array([st1[1], st1[5]]) - f0) / dv,
                        (np.array([st2[1], st2[5]]) - f0) / dv,
                    ])
                    try:
                        delta = np.linalg.solve(J, -f0)
                        vy1_use += float(np.clip(delta[0], -0.3, 0.3))
                        vy2_use += float(np.clip(delta[1], -0.3, 0.3))
                    except np.linalg.LinAlgError:
                        break

            # ADK 2e transverse suppression weight
            w_trans = math.exp(
                -math.sqrt(2.0 * IP1_AU) * vy1_use * vy1_use / max(Em1, 1e-9)
                - math.sqrt(2.0 * IP2_AU) * vy2_use * vy2_use / max(Em2, 1e-9)
            )
            # Longitudinal ADK ionization factor (also drops with 1/sqrt(1+eps^2)!)
            adk_lon = math.exp(
                -2.0 * (2.0 * IP1_AU) ** 1.5 / (3.0 * max(Em1, 1e-6))
                - 2.0 * (2.0 * IP2_AU) ** 1.5 / (3.0 * max(Em2, 1e-6))
            )
            # Return kinetic energy
            vx1_r = -(s / omega) * (math.sin(pr) - math.sin(p1))
            vx2_r = -(s / omega) * (math.sin(pr) - math.sin(p2))
            vy1_r = vy1_use + (s * eps / omega) * (math.cos(pr) - math.cos(p1))
            vy2_r = vy2_use + (s * eps / omega) * (math.cos(pr) - math.cos(p2))
            Ek_tot = 0.5 * (vx1_r**2 + vy1_r**2 + vx2_r**2 + vy2_r**2)
            return {
                "vy1_req": vy1_use,
                "vy2_req": vy2_use,
                "w_trans": w_trans,
                "w_lon": adk_lon,
                "w_tot": w_trans * adk_lon,
                "E_der_eV": (I0_AU + Ek_tot) * HA_EV,
            }

        c1_nov = eval_case(best_c1, False)
        c1_vee = eval_case(best_c1, True)
        c2_nov = eval_case(best_c2, False)
        c2_vee = eval_case(best_c2, True)
        c3_nov = eval_case(best_c3, False)
        c3_vee = eval_case(best_c3, True)
        der_results.append({
            "eps": eps,
            "c1_nov": c1_nov,
            "c1_vee": c1_vee,
            "c2_nov": c2_nov,
            "c2_vee": c2_vee,
            "c3_nov": c3_nov,
            "c3_vee": c3_vee,
        })

    # Normalize relative yields to eps = 0
    for key in ["c1_nov", "c1_vee", "c2_nov", "c2_vee", "c3_nov", "c3_vee"]:
        w0 = der_results[0][key]["w_tot"]
        wt0 = der_results[0][key]["w_trans"]
        wl0 = der_results[0][key]["w_lon"]
        for r in der_results:
            r[key]["rel_yield"] = r[key]["w_tot"] / max(w0, 1e-300)
            r[key]["rel_trans"] = r[key]["w_trans"] / max(wt0, 1e-300)
            r[key]["rel_lon"] = r[key]["w_lon"] / max(wl0, 1e-300)

    return {
        "omega_au": omega,
        "E0_au": E0,
        "Up_eV": Up_eV,
        "case1_phases": best_c1,
        "case2_phases": best_c2,
        "case3_phases": best_c3,
        "ser": ser_results,
        "der": der_results,
    }


def main():
    omega = 0.11390838  # 400 nm
    E0 = 0.160141       # I = 0.90e15 W/cm^2 (exact match to 1e & 2e 400 nm grid)
    eps_list = [round(0.05 * i, 2) for i in range(11)]
    res = solve_2e_der_ellipticity(omega, E0, eps_list)

    out_json = os.path.join(ROOT, "results", "semiclassical_2e_ellip_predictions.json")
    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    with open(out_json, "w") as f:
        json.dump(res, f, indent=2)

    print(f"=== 2D Elliptical Semiclassical 2e Prediction (400 nm, I=0.90e15 W/cm^2, Up={res['Up_eV']:.2f} eV) ===")
    print(f"{'eps':>5} | {'1e SER Y/Y0':>11} | {'2e C1 (Vee=0)':>13} | {'2e C1 (Vee=1)':>13} | {'2e C2 (Vee=0)':>13} | {'2e C2 (Vee=1)':>13} | {'E_DER C2(eV)':>12}")
    print("-" * 96)
    for s, d in zip(res["ser"], res["der"]):
        print(
            f"{s['eps']:5.2f} | {s['ser_rel_yield']:11.3e} | "
            f"{d['c1_nov']['rel_yield']:13.3e} | {d['c1_vee']['rel_yield']:13.3e} | "
            f"{d['c2_nov']['rel_yield']:13.3e} | {d['c2_vee']['rel_yield']:13.3e} | "
            f"{d['c2_vee']['E_der_eV']:12.1f}"
        )
    print(f"\nSaved -> {out_json}")


if __name__ == "__main__":
    main()
