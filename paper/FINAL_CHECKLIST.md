# Physical Review Letters — Final Publication Sign-Off Checklist (`he2e-ii-elliptical-der`)

**Manuscript:** *"Cooperative Two-Electron Ellipticity Law and Circularly Polarized Double-Electron Recombination in Six-Dimensional Helium"*
**Authors:** Rui Zhu and Marcelo F. Ciappina
**Branch / Verified Commits:** `swarm/zerg-referee-p2` — Paper commit `42cd437`, Formal & Audit commit `d347c45`
**Final Consensus Status:** **UNANIMOUS ACCEPT / PUBLISH AS IS (`P2_SIGNED_OFF`)**
- **Referee A (Ultrafast AMO & Experimentalist Perspective, `@ref-p2-amo`):** Round 1 Major Revision (`paper/review_round_1_amo.md`, 4 Major Comments A1–A4) $\rightarrow$ Round 2 **ACCEPT / PUBLISH AS IS** (`paper/review_round_2_amo.md`, 4/4 Major Comments resolved).
- **Referee B (6D TDSE, Gauge Theory, Semiclassical/SFA & Formal Proofs, `@ref-p2-comp`):** Round 1 Major Revision (`paper/review_round_1_comp.md`, 6 Major Comments B1–B6 + 5 Minor B1–B5) $\rightarrow$ Round 2 **ACCEPT / PUBLISH AS IS** (`paper/review_round_2_comp.md`, `P2_REF_COMP_ACCEPT`).
- **Formal & Numerical Gate (`@p2-formal`):** Final Post-Revision Audit **PASS** (`Layer 1+2: 583/583 PASS`, `Lean 4: 50/50 PASS`, `Quality Gate: 36/36 PASS`).

---

## 1. Verified APS *Physical Review Letters* Build & Craft Metrics

| Verification Gate | Verified Result | Status |
| :--- | :--- | :---: |
| **Official APS PRL Word Count** (`scripts/verify_prl_quality.py`) | **`3,658 / 3,750`** (`prose+inlines = 2,058`, `captions = 370`, `figures = 1,045` [Fig. 1: 262, Fig. 2: 145, Fig. 3: 325, Fig. 4: 313], `Table I = 137` [19 lines], `equations = 48`) | **PASS** |
| **Main Text Compilation** (`paper/manuscript_prl.pdf`, 7 pp.) | Clean `pdflatex` + `bibtex`: `0` fatal errors, `0` Overfull `\hbox`, `0` undefined/multiply-defined/hyperref warnings | **PASS** |
| **Supplemental Material Compilation** (`paper/supplemental_prl.pdf`, 14 pp.) | Clean `pdflatex` + `bibtex`: `0` fatal errors, `0` Overfull `\hbox`, `0` undefined/multiply-defined/hyperref warnings | **PASS** |
| **Raw-to-LaTeX Traceability** (`scripts/audit_layer2_raw_to_latex.py`) | **`529 / 529` checks PASSED** (live-parsed Main Text & SM tables/prose at strict half-ULP precision; zero hardcoded bypasses) | **PASS** |
| **Layer 1 + Swarm 6D Numerics** (`audit_swarm_p2_numerics.py` + Peak-Pulse Test 7) | **`54 / 54` PASSED** + 3 full-pulse-peak ($f_{\max}=1.000$) interacting 6D RK4 checks ($2p^2\,{}^1P^e$ & $(1,2,2,+1)$ C++ vs RK4 rel. err. $\le 1.54\times 10^{-5}$; all-sector forbidden $z$-parity $\le 1.70\times 10^{-30}$) | **PASS** |
| **Lean 4 Formal Verification** (`formal/EllipticalHHGProofs.lean`, Lean v4.35.0) | **`50 / 50` theorems PASSED** (`0 sorry`, `0` custom `axiom` verified via `#print axioms` on every theorem: full $V_{ee}^{(k)}$ $z$-parity, discrete Cauchy–Schwarz bin PSD & $|S_3|\le S_0$, chirality flip, general-$N$ uncorrelated DER vanishing, rational $1/\sqrt{2}$ half-width narrowing) | **PASS** |
| **Anti-Slop, Citation Order & Visual PDF Audit** (7 Main + 14 SM pages via `pdftoppm`) | **`36 / 36` Quality Gate PASSED**: strict monotonic citation order (`Figs. 1–4`, `(a)->(b)`, `Table I`; `Figs. S1–S4`, `(a)->(d)`, `Tables S1–S7`), `0.00 pt` panel-letter alignment across all 6 multipanel figures, zero subplot titles, zero interior floating boxes, uniform `10.0 pt` rounded exterior legends, zero raw CLI/code/filename/Lean tokens, zero dangling `×`/`\times` suffixes, `Data availability` & `Acknowledgments` intact | **PASS** |

---

## 2. Summary of Key Verified Physical & Numerical Results

- **Zero-Free-Parameter Cooperative Ellipticity Law (Main Text Table I, Fig. 3):**
  - 6D SER (`H17–H23`, $52.7\text{--}71.3\,\mathrm{eV}$, $\lambda=400\,\mathrm{nm}$, $I=0.90\times 10^{15}\,\mathrm{W/cm^2}$): $\alpha_{\mathrm{SER}} = 30.8$ ($\varepsilon_{1/2} = 0.150$), matching pulse-matched eight-cycle converged 3D Tong--Lin SAE ($l_{\max}=12$: $\alpha_{\mathrm{H21}} = 34.0$, $\varepsilon_{1/2} = 0.143$; `H17–H23` mean $33.3$), 2D semiclassical 1e ($29.8$), and exact complex-time 1e-SFA ($34.3$ at H21; caustic $35.0$).
  - 6D DER clean peak harmonics (`H33, H35, H43, H45, H47`, unified dip threshold odd/even $< 0.4 \implies \{\mathrm{H31, H37, H41}\}$): $\alpha_{\mathrm{DER}} = 65.6$ ($\varepsilon_{1/2} = 0.103$), yielding $\alpha_{\mathrm{DER}}/\alpha_{\mathrm{SER}} = 2.13$ and $\varepsilon_{1/2}^{\mathrm{DER}}/\varepsilon_{1/2}^{\mathrm{SER}} = 0.685 \approx 1/\sqrt{2}$ (robust to `H39` valley inclusion: median $64.5$; all-8 DER median $63.3$, ratio $2.06$).
  - Parameter-free $[Y_{\mathrm{SER}}]^2$ ($\alpha = 61.5$, $\varepsilon_{1/2} = 0.106$) and exact parameter-free complex-time elliptical 2e-SFA ($1+2$ caustic $79.4$ / plateau $76.7$; $1+3$ caustic $86.6$ / plateau $83.5$; $1+1$ caustic $95.5$ / plateau $91.0$; near-caustic budget $73.1\%\text{--}74.2\%$ transverse vs. $25.8\%\text{--}26.9\%$ longitudinal) bracket the 6D TDSE and 2D trajectory results ($1+2$: $73.0$, $1+3$: $84.1$, $1+1$: $93.3$; full $(a, r_{\mathrm{ex}})$ sensitivity bounds disclosed in SM Table S6).
- **Resolution of 293-Channel ($l_{\max}=4$) SER Steepening (SM Table S3, Fig. S4(a)–(b)):**
  - Matched eight-cycle 3D SAE velocity-gauge ladder ($l_{\max} = 3, 4, 5, 6, 8, 12, 16, 31$) reproduces the exact 6D $l_{\max}=4$ $55\text{--}75\,\mathrm{eV}$ overshoot ($27.49 \to 54.76$ vs. 6D $32.45 \to 59.14$) and `H19` interference trough/sign flip ($\beta = 98.32, S_3/S_0 = -0.35$ vs. 6D $104.43, -0.32$) before relaxing smoothly at $l_{\max} \ge 12$ to $\beta_{55\text{--}75} = 33.96$, $\beta_{50\text{--}75} = 32.60$, $\beta_{\mathrm{H21}} = 33.99$. On the matched $50\text{--}75\,\mathrm{eV}$ window, 293-ch gives $\alpha_{\mathrm{SER}}^{(293)} = 43.3$ vs. 112-ch $40.5$ (internal DER/SER ratio $1.77\text{--}2.72$).
- **Basis-Stable Band-Integrated Stokes Invariants & Lateral $k \ge 1$ Scattering (Main Text Fig. 4(b), SM Table S5, Fig. S4(c)):**
  - Full DER plateau ($100\text{--}155\,\mathrm{eV}$, $\varepsilon = 0.20$): net circularity $S_3^{\mathrm{band}}/S_0^{\mathrm{band}} = +0.430$ (112-ch) vs. $+0.427$ (293-ch) — basis-invariant to $0.7\%$, strongly reshaped relative to monopole-only $K_{\max}=0$ ($+0.736$), and rising to $+0.529$ ($\varepsilon=0.30$) and $+0.807$ ($\varepsilon=0.45$).
  - Pre-caustic upper DER band ($130\text{--}148\,\mathrm{eV}$, `H43–H47`, $\varepsilon=0.20$): $k \ge 1$ lateral repulsion suppresses net circularity by factors of $6.5\text{--}7.5$ across both bases ($+0.834 \to +0.111$ in 112-ch and $+0.127$ in 293-ch), cleanly benchmarked against converged 3D SAE ($l_{\max}=31$) SER circularity ($+0.179$ over $50\text{--}75\,\mathrm{eV}$).

---

## 3. Bibliography & `[VERIFY_REF]` Audit (`paper/refs_prl.bib`)

- **Total Cited Entries:** **28 / 28** substantive references + `@misc{SM}` footnote (`29` rendered bibliography items in Main Text; `8` cited in SM).
- **Verification Result:** **100% VERIFIED** against Crossref / publisher records (27/27 DOIs confirmed exact, including `Wang2026NatPhot`, *Nat. Photonics* **20**, 1092–1098 (2026), DOI `10.1038/s41566-026-01976-2`; plus `Muller1999LP`, *Laser Phys.* **9**, 138–148 (1999), verified via AMOLF/publisher record where *Laser Physics* 1999 has no Crossref DOI).
- **`[VERIFY_REF]` List:** **`NONE` (`0` unverified references).**

---

## 4. Experimentalist-Overlay Readiness Notes (for Incoming Wang *et al.* Waveplate Scans)

The manuscript, Supplemental Material (Sec. S7, Table S7, Fig. S4(d)), and repository tooling are fully prepared to ingest and overlay raw experimental quarter-wave-plate (QWP) scan data from the experimental group the instant calibrated tables arrive:

1. **Validated Forward & Ingestion Pipeline:** `scripts/experimentalist_overlay.py` (`13 / 13` self-tests passed in `results/zerg_audit/experimentalist_overlay_selftest.json`, peak RSS `97.43 MiB`, 3D confocal Jacobian verified against 2D cylindrical $(r,z)$ quadrature to `2.10e-14`).
2. **Drop-In Input Templates Ready:**
   - Experimental scan CSV schema: `results/zerg_audit/experimentalist_input_template.csv` (required columns: `regime`, `yield`, plus either `theta_qwp_deg` or `eps`; optional: `yield_err`, `pol_geometry` [`s` or `p`], `harmonic_or_band`, `intensity_1e15_Wcm2`, `s3_over_s0`, `s3_err`, `notes`).
   - Optical retardance / waveguide / grating diattenuation Jones calibration schema: `results/zerg_audit/experimentalist_qwp_calibration_template.json`.
3. **One-Command Overlay Execution:**
   ```bash
   /home/marcelo-group/miniconda3/envs/lcd/bin/python scripts/experimentalist_overlay.py \
     --input-csv <path/to/experimental_qwp_scan.csv> \
     --calibration-json <optional_jones_calibration.json> \
     --focal-geometry confocal_3d --family 1+3 --intensity 2.25 \
     --out-dir results/zerg_audit/exp_overlay
   ```
4. **Physical Benchmark Already Locked In:** At $I_0 = 2.25\times 10^{15}\,\mathrm{W/cm^2}$, 3D confocal Gaussian focal-volume averaging over the zero-free-parameter cooperative law yields $\varepsilon_{1/2}^{\mathrm{SER}} = 0.139$ and $\varepsilon_{1/2}^{1+3} = 0.080$ (**width ratio `0.573`** vs. Wang *et al.*'s measured $s$-polarized ratio **`0.571`** [$8^\circ/14^\circ$] and ideal-QWP $\varepsilon_{1/2}$ ratio `0.570`), requiring zero empirical fitting parameters when overlaying experimental curves onto Fig. 3(a) or Fig. S4(d).
