# Point-by-Point Response to Referees — Round 1

**Manuscript:** *Cooperative Two-Electron Ellipticity Law and Circularly Polarized Double-Electron Recombination in Six-Dimensional Helium*  
**Authors:** Rui Zhu and Marcelo F. Ciappina  
**Target Journal:** *Physical Review Letters*

We thank both Referee A (Ultrafast AMO Physics & Experiment) and Referee B (6D TDSE, Gauge Theory, Semiclassical/SFA Theory & Formal Verification) for their unusually thorough, rigorous, and constructive critiques. Every single Major and Minor Comment identified a genuine scientific, numerical, or expositional improvement. Rather than hand-waving any concern, we have executed all requested new numerical controls, independent quantum-orbit benchmarks, full-pulse-peak cross-algorithm tests, and formal algebraic proofs, and revised both the Main Text (`manuscript_prl.tex`), Supplemental Material (`supplemental_prl.tex`), and all publication figures (`Figs. 1–4` and `Figs. S1–S4`) accordingly while staying strictly within the official APS PRL 3,750-word limit (**3,658 / 3,750 APS word equivalents**, 0 LaTeX errors, 0 Overfull `\hbox`, 0 warnings, `0.00 pt` panel-letter alignment across all multipanel figures, and `>= 10.0 pt` rounded legends throughout).

---

## Response to Referee A (AMO Physics & Experimentalist Perspective)

### Major Comment A1 — 293-Channel SER Steepening ($\alpha_{\mathrm{SER}}^{(293)} = 59.1$), Apples-to-Oranges Window Mismatch, and 3D SAE $l_{\max}$ Convergence Proof
*Referee A noted that Table I mixed the unweighted `H17–H23` (`52.7–71.3 eV`) multi-point mean (`30.8`) with the continuous `55–75 eV` band integral (`59.1`), which omits `H17` (`33.7`) and starts at `H19` (`58.9 eV`), where 293-ch hits an `l_max=4` destructive-interference trough, and demanded a matched 3D SAE velocity-gauge `l_max = 3..31` convergence ladder plus a harmonic-by-harmonic/matched-window breakdown.*

**Resolution & New Numerical Controls:**
1. **Matched eight-cycle 3D SAE velocity-gauge $l_{\max}$ convergence ladder (`l_max = 3, 4, 5, 6, 8, 12, 16, 31`):** On the exact same eight-cycle $400\,\mathrm{nm}$, $I=0.90\times 10^{15}\,\mathrm{W/cm^2}$ pulse, radial grid ($N_r=448,\Delta r=0.16\,\mathrm{a.u.}$), and quartic absorber ($w_{\mathrm{abs}}=28.0, V_{\max}=6.0\,\mathrm{a.u.}$) as our 6D calculations, pure single-electron 3D Tong–Lin SAE helium reproduces the **exact 6D 293-channel ($l_{\max}=4$) SER overshoot and `H19` circularity sign flip harmonic-by-harmonic** before relaxing smoothly to the converged asymptote for $l_{\max}\ge 12$ (new **SM Table S3** and **SM Fig. S4(a)–(b)**):
   - $l_{\max}=3$: 3D SAE `55–75 eV` $\beta = 27.49$, `50–75 eV` $= 37.69$, `H19` $= 29.57$ ($S_3/S_0=+0.68$), `H21` $= 28.90$ ($+0.49$) [cf. 6D 112-ch: `32.45`, `40.51`, `H19 = 42.09 (+0.79)`, `H21 = 27.38 (+0.54)`].
   - $l_{\max}=4$: 3D SAE `55–75 eV` jumps to **`54.76`**, `50–75 eV` $= 41.09$, **`H19 = 98.32 (-0.35)`**, **`H21 = 60.51 (+0.68)`**, `H23 = 50.95 (+0.56)` [cf. 6D 293-ch: **`59.14`**, `43.26`, **`H19 = 104.43 (-0.32)`**, **`H21 = 64.61 (+0.69)`**, `H23 = 48.43 (+0.51)`]. Halving $\Delta t = 0.010 \to 0.005$ at $l_{\max}=4$ alters $\beta$ by $<0.01$ and $S_3/S_0$ by $<2\times 10^{-4}$, proving the excursion is purely angular truncation.
   - $l_{\max}=5 \to 6 \to 8 \to 12 \to 16 \to 31$: 3D SAE `55–75 eV` relaxes monotonically back down (`46.15 -> 31.41 -> 31.18 -> 33.87 -> 33.88 -> 33.96`), `50–75 eV` converges to **`32.60`**, and `H21` converges to **`33.99`**. A full 11-point matched eight-cycle scan at converged $l_{\max}=12$ gives $\alpha_{\mathrm{H21}}=34.0$ ($\varepsilon_{1/2}=0.143$, $Y_{0.30}/Y_0=4.66\times 10^{-2}$) and `H17–H23` mean $33.3$ ($\varepsilon_{1/2}=0.144$), now replacing the earlier 10-cycle SAE reference in **Main Text Table I** and **Fig. 3(a)–(b)**.
2. **Matched-window SER/DER transparency:** In **Main Text Table I (Footnote b)**, **Fig. 3(b)** (now displaying both matched 293-ch `50–75 eV` SER and `125–155 eV` DER bars), Main Text p. 3, and **SM Sec. S4.2 / Table S3**, we report both the matched `50–75 eV` SER value ($\alpha_{\mathrm{SER}}^{(293)} = 43.3$ vs 112-ch $40.5$, yielding internal 293-ch DER/SER ratios of **`1.77–2.72`**) and the `55–75 eV` value ($59.1$, with `H19` carrying $39.5\%$ Hann / $45.4\%$ $\sin^4$ of $\varepsilon=0$ power and dropping into an `odd/even = 0.243/0.222` trough confirmed in dipole-length extraction too: $\alpha_{\mathrm{dip}}(\mathrm{H19})=90.4$, $\mathrm{H21}=79.0$).

---

### Major Comment A2 — Circularity Sign Flips, `SNR < 10` Masking in Fig. 4(b), Band-Integrated Stokes Invariants, and Converged 3D SAE Circularity Benchmark
*Referee A flagged mixed unsigned/signed circularity notation on line 129, noise-floor (`SNR < 10`) points `H45–H47` plotted in Fig. 4(b) at $\varepsilon=0.45$, missing band-integrated Stokes invariants, and omission of converged 3D SAE SER circularity.*

**Resolution & New Diagnostics:**
1. **Consistent signed $S_3/S_0$ and post-caustic physics:** Main Text p. 5 and **SM Sec. S4.2 / S5** now use strictly signed $S_3/S_0$ whenever helicity flips are quoted (`H33: -0.04 -> +0.44`, `H35: +0.73 -> +0.41`, and post-caustic `H49: +0.66 -> -0.40`), explicitly explaining both the $\varepsilon=0.20$ interference minima (`H33, H35` contrast $0.30\text{--}0.44$) and the field-reduced post-caustic position of `H49` ($151.9\,\mathrm{eV}$ above the $\varepsilon=0.20$ eight-cycle $1+3$ cutoff $<148\,\mathrm{eV}$).
2. **Strict `SNR >= 10` masking in Main Text Fig. 4(b) & revised Fig. 1(b):** We now document exact $\varepsilon=0.45$ Hann ($\sin^4$) SNRs (`H43: 20.3 [14.4]`, `H45: 11.4 [8.3]`, `H47: 7.8 [5.5]`, `H49: 3.2 [2.0]`) in **SM Sec. S5** and strictly withhold `H45–H49` at $\varepsilon=0.45$ in **Main Text Fig. 4(b)** (consistent with SM Fig. S2(a)). In **Fig. 1(b)**, we replaced single-harmonic `|S_3|/S_0 <= 0.88` with the basis-stable band-integrated figure `Band S_3/S_0 <= 0.81`.
3. **Basis-stable band-integrated Stokes invariants (Main Text p. 5, Fig. 4(b), SM Table S5, SM Fig. S4(c)):** Continuous energy-integrated Stokes invariants ($S_3^{\mathrm{band}}/S_0^{\mathrm{band}}$, $\langle|S_3|\rangle/S_0$, $P_{\mathrm{band}}$, $\psi_{\mathrm{band}}$) reveal striking basis robustness:
   - Across the entire **`100–155 eV` DER plateau** at $\varepsilon=0.20$, net circularity agrees to **`0.7%`** between 112 and 293 channels (**`+0.430` vs `+0.427`**, plotted as the solid black bar in Main Text Fig. 4(b); rising in 112-ch to `+0.529` at $\varepsilon=0.30$ and `+0.807` at $\varepsilon=0.45$), strongly suppressed below monopole-only $K_{\max}=0$ (`+0.736`).
   - Across the pre-caustic **`130–148 eV` window (`H43–H47`)**, activating $k\ge 1$ lateral repulsion suppresses net circularity by factors of **`6.5–7.5`** in both bases (**`+0.834 -> +0.111`** in 112-ch and **`+0.127`** in 293-ch).
4. **Converged 3D SAE circularity benchmark:** **SM Table S3** and **SM Fig. S4(b)** trace 3D SAE $S_3/S_0$ across $l_{\max}=3\text{--}31$, converging smoothly to `+0.15–+0.22` across `H17–H23` (net `+0.179` over `50–75 eV`, `+0.158` over `55–75 eV`). **Main Text Fig. 4(b)** now overlays converged 3D SAE ($l_{\max}=31$, teal open circles) directly in the SER band, cleanly separating low-$l_{\max}$ SER truncation from $k\ge 1$ lateral-scattering helicity reshaping in DER.

---

### Major Comment A3 — Experimental Comparability to Wang *et al.* (2026)
*Referee A flagged the misleading intensity claim on line 69 and demanded quantitative $\alpha(I)$ intensity scaling, Gaussian focal-volume intensity averaging, an explanation of $s$-pol (`14 -> 8 deg`) vs $p$-pol (`48 -> 25 deg`) QWP ratios, macroscopic phase-matching discussion, and a calibrated forward pipeline for experimentalist overlay.*

**Resolution & New Modeling:**
1. **Corrected intensity statement (Main Text p. 3):** Explicitly clarified that $\lambda = 400\,\mathrm{nm}$ matches Ref.~\cite{Wang2026NatPhot}, while $I=0.90\times 10^{15}\,\mathrm{W/cm^2}$ ($2.0\%$ total ionization loss) is a non-saturating single-atom regime below the $1.7\text{--}2.25\times 10^{15}\,\mathrm{W/cm^2}$ water-window regime of Ref.~\cite{Wang2026NatPhot}.
2. **Intensity scaling & 3D confocal Gaussian focal-volume averaging (Main Text p. 4, SM Sec. S7, Table S7, Fig. S4(d)):**
   - Exact complex-time elliptical 2e-SFA across $I_0\in[0.90,2.25]\times 10^{15}\,\mathrm{W/cm^2}$ shows individual decay rates steepening ($\alpha_{\mathrm{SER}}: 35.0 \to 51.3$, ideal QWP FWHM $16.0^\circ \to 13.3^\circ$; $\alpha_{1+3}: 86.6 \to 117.7$, $10.2^\circ \to 8.8^\circ$) while the DER/SER half-width ratio stays nearly invariant ($0.636\text{--}0.660$).
   - Exact 3D confocal Gaussian focal-volume averaging (verified against 2D cylindrical $(r,z)$ quadrature to $2.1\times 10^{-14}$) broadens SER slightly while pinning higher-nonlinearity $1+3$ DER near the focal peak, yielding width ratio **`0.573`** at $2.25\times 10^{15}\,\mathrm{W/cm^2}$ ($\varepsilon_{1/2}: 0.139 \to 0.080$), directly matching the measured $0.571$ ($8^\circ/14^\circ$) $s$-polarized ratio.
3. **$s$-pol vs $p$-pol QWP calibration, macroscopic phase matching, and overlay pipeline:** Explained quantitatively in Main Text p. 4 and **SM Sec. S7 / Table S7** why any polarization-dependent optical/waveguide mapping $\varepsilon_{\mathrm{eff}}(\theta_{\mathrm{QWP}})=\kappa_{s/p}\theta_{\mathrm{QWP}}+O(\theta_{\mathrm{QWP}}^3)$ rescales raw $s$- and $p$-polarized FWHMs while canceling $\kappa_{s/p}$ to leading order in the DER/SER width ratio ($0.570$ ideal-QWP $s$-pol, $0.519$ calibrated $p$-pol), addressed hollow-core waveguide ionization dispersion and longitudinal dipole-phase considerations, and verified a plug-and-play Jones-matrix + focal-averaging forward pipeline ready for direct experimentalist data overlay.

---

### Major Comment A4 — Dip Contradiction (`H29` vs `H39`), Window Harmonization, Compiled-PDF Legibility, and Plain-Physics Definitions
**Resolution:**
1. **Unified objective dip classification:** Both **Main Text Fig. 3(b)** and **SM Fig. S2(a)–(b)** now enforce the exact same objective threshold—**odd-to-even contrast $<0.4$ at $\varepsilon=0$**—which flags the identical three destructive-interference dips **`{H31, H37, H41}`** (contrasts $0.09\text{--}0.21$, cleanly separated from all other harmonics $\ge 0.47$) in both Hann and $\sin^4$ windows. `H39` (contrast $1.00/1.08$, $29$-fold $K_{\max}=0$-suppressed valley) is plotted consistently as a filled circle in both figures; Main Text p. 3 and SM Sec. S5 confirm that $\alpha_{\mathrm{DER}}$ is robust whether `H39` is excluded (`65.6`) or included (median `64.5`, mean `60.5`; all-8 DER median `63.3`, ratio `2.06`).
2. **Harmonized energy windows:** Standardized the primary SER window to **`50–75 eV`** and primary DER window to **`100–155 eV`** across all figure shadings (Figs. 2, 3b, 4b, S1) and prose, clearly designating `125–155 eV` as the upper-DER sub-band well above the $97.0\,\mathrm{eV}$ $\mathrm{He}^+$ cutoff and `130–148 eV` as the pre-caustic `H43–H47` window.
3. **Compiled-PDF typography & legibility:** Raised every legend font across Main Text Figs. 2–4 and SM Figs. S1–S4 to **`10.0 pt`** (with uniform rounded boxes `fancybox=True`, zero overhang, `0.00 pt` panel-letter alignment, colorbar label `12.5 pt`, ticks `>= 11.0 pt`), tightened Fig. 2's legend-to-top-axis gap, set SM Figs. S1, S2, S4 to `width=\textwidth`, and visually inspected all 7 Main Text and 14 SM compiled PDF pages.
4. **Plain-physics definitions & APS length:** Defined `multipole orders k >= 1` in the Abstract, $I_{p1}=24.59\,\mathrm{eV}$, $I_{p2}=54.42\,\mathrm{eV}$, and $U_p=E_0^2/(4\omega^2)$ on first appearance in the Introduction, the full Legendre multipole expansion $V_{ee}=\sum_{k=0}^{K_{\max}}(r_<^k/r_>^{k+1})P_k(\hat{\bm{r}}_1\cdot\hat{\bm{r}}_2)$ and $K_{\max}=0$ in the Model section, and Ehrenfest acceleration $\bm{a}(t)$, Hann window $w(t)$, and bin-integrated $S_3/S_0$ before $\tilde{\bm{a}}(\Omega)$, while keeping total official APS PRL length at **`3,658 / 3,750` words**.

---

## Response to Referee B (6D TDSE, Gauge Theory, Semiclassical/SFA & Formal Verification)

### Major Comment B1 — Truncated Velocity-Gauge Commutator Algebra ($O(r_j^0)$ vs $O(1/r_j)$) and Linear ($\varepsilon=0$) Length-Gauge 6.0-Fold Excess
**Resolution:**
1. Corrected both **Main Text p. 2** and **SM Sec. S3 [Eqs. (S9)–(S10)]**: we explicitly write $[\hat{p}_{x,j,\mathrm{trunc}},\hat{p}_{y,j,\mathrm{trunc}}]=-[\hat{x}_{j,\mathrm{trunc}},\hat{y}_{j,\mathrm{trunc}}]\partial_{r_j}^2 + O(1/r_j)$ with $\|[\hat{x}_{j,\mathrm{trunc}},\hat{y}_{j,\mathrm{trunc}}]\|_2=3/7\approx 0.4286$ at $l_{\max}=3$, stating accurately that the radial-advection boundary commutator stays **radially bounded** [$O(A_0^2 k_r^2 r_j^0)$ instead of diverging as $O(E_0^2 r_j^2)$], while only the centrifugal coupling sub-term decays as $1/r_j$, paired with analytical removal of the continuum quiver phase $\exp[i\bm{A}(t)\cdot(\bm{r}_1+\bm{r}_2)]$.
2. Explicitly explained in **SM Sec. S3** why even at linear polarization ($\varepsilon=0$), length gauge at $l_{\max}=3\ll A_0 r_{\mathrm{exc}}$ suffers angular boundary reflection that inflates raw `55–75 eV` SER by a factor of **`6.03`** ($2.85$ vs $4.73\times 10^{-1}$) and raw `100–155 eV` DER by a factor of **`2.97`** ($1.76\times 10^{-6}$ vs $5.92\times 10^{-7}$).

---

### Major Comment B2 — Mid-Pulse ($\max_t$) vs Post-Pulse ($t=T_p$) Exchange Residuals in Table S2 & Sec. S4.1
**Resolution:**
Updated **SM Table S2** (splitting into explicit `Exch. max_t` and `Exch. t=T_p` columns), **Footnote a**, and **Sec. S4.1** to distinguish mid-pulse peak versus post-pulse residuals accurately:
- During the pulse ($t\approx 180\text{--}208\,\mathrm{a.u.}$), the peak exchange residual strictly obeys $O(\Delta t^2)$ scaling from the $L=L_{\max}<2l_{\max}$ sequential-advection projection commutator: in 52-ch, halving $\Delta t=0.010\to 0.005$ reduces $\max_t$ from $1.07\times 10^{-7}$ to $2.67\times 10^{-8}$ (factor of **`3.99`**, matching $4.00$ within $0.2\%$), and 112-ch ($\varepsilon=0.20$) gives $5.83\times 10^{-7}$ vs 293-ch $8.42\times 10^{-9}$.
- After the pulse ends ($\bm{A}(T_p)=\bm{0}$) and outgoing continuum packets are absorbed, the final $t=T_p$ residual decays to $5.5\text{--}6.7\times 10^{-15}$ in Nyquist-safe $l_{\max}=4$ runs, whereas Nyquist aliasing at $l_{\max}=4,\Delta t=0.010$ leaves a $3.53\times 10^{-10}$ core residual.

---

### Major Comment B3 — 293-Channel SER Steepening & Single-Harmonic Circularity Flips
**Resolution:**
Fully resolved jointly with Referee A's A1 & A2 via the matched eight-cycle 3D SAE velocity-gauge $l_{\max}=3\text{--}31$ convergence ladder (**SM Table S3**, **SM Fig. S4(a)–(b)**), harmonic-by-harmonic dipole/acceleration check (`H19` trough), and continuous band-integrated Stokes invariants (**SM Table S5**, **SM Fig. S4(c)**, **Main Text Fig. 4(b)**).

---

### Major Comment B4 — 2D Semiclassical Parameter Sensitivity, Case I Energy Consistency, and Parameter-Free Complex-Time Elliptical 2e-SFA Benchmark
**Resolution:**
1. **Exact complex-time elliptical 1e/2e-SFA benchmark (Main Text Table I & SM Sec. S6 / Table S6):** Solved the coupled time-origin-invariant ($2\pi$-shift error $\le 8.9\times 10^{-16}$) complex saddle-point equations with **zero soft-core parameter $a$ and zero tunnel-exit clamp $r_{\mathrm{ex}}$**. At $I=0.90\times 10^{15}\,\mathrm{W/cm^2}$, exact 1e-SFA gives $\alpha_{\mathrm{SER}}=35.02$ (caustic) and $34.30$ at H21 (full Hessian $33.65$, $93.0\%$ trans / $7.0\%$ lon); exact 2e-SFA gives caustic rates `1+2: 79.38 (0.093)`, `1+3: 86.63 (0.089)`, `1+1: 95.50 (0.085)` and plateau (`-0.5 U_p`) rates `76.73, 83.52, 91.02`, with an analytical near-caustic envelope-theorem budget of `73.1–74.2%` transverse / `25.8–26.9%` longitudinal—independently confirming Eq. (S19)'s `72–79%` / `21–28%` breakdown.
2. **Full disclosure of active tunnel-exit clamps, `(a, r_ex)` sensitivity, and Case I energy consistency:** Main Text p. 4 now reserves "parameter-free" strictly for $[Y_{\mathrm{SER}}]^2$ and exact 2e-SFA while qualifying that the $V_{ee}=1$ 2D trajectory model uses fixed softening/exit parameters. **SM Sec. S6 & Table S6** explicitly disclose that $r_{\mathrm{ex},1}=3.0$ and $r_{\mathrm{ex},2}=2.5\,\mathrm{a.u.}$ are active at every $\varepsilon$ (since $I_{p1}/|\bm{E}|=5.67\text{--}5.93$, $I_{p2}/|\bm{E}|=12.99\text{--}13.31\,\mathrm{a.u.}$), tabulate full sensitivity across $a\in[0.2,2.5]\,\mathrm{a.u.}$ and clamped/unclamped/rotated exits (`1+2: 72.3–77.6`, `1+3: 80.2–85.8`, `1+1: 86.4–100.4`), clarify the omitted $-Z\bm{r}_j/r_j^3$ and $\tau_1^{-3}\tau_2^{-3}$ factors, and resolve the Case I symmetric ($164.3\,\mathrm{eV}$) versus offset-launch ($\phi_2=\phi_1+0.04$, $166.9\,\mathrm{eV}$) energy note transparently.

---

### Major Comment B5 — Full-Pulse-Peak Layer 1 Test 7 Benchmark & Direct Unnatural-Parity Cross-Check
**Resolution:**
Upgraded Test 7 in **SM Sec. S2 & Table S1** with three **full-pulse-peak** ($f_{\max}=1.0000$, $|\bm{E}|_{\max}=0.327\text{--}0.345\,\mathrm{a.u.}$) interacting 6D benchmarks ($V_{ee}=1, \varepsilon=0.35, \mathrm{CEP}=0.25, E_0=0.40, N_r=10, \Delta r=0.40, \Delta t_{\mathrm{prop}}=0.002, \Delta t_{\mathrm{RK4}}=0.001$), reporting all parameters ($\omega, T_p, t_{\mathrm{total}}, \Delta t_{\mathrm{prop}}, \Delta t_{\mathrm{RK4}}$) explicitly:
- $l_{\max}=1, L_{\max}=2$ ($\omega=0.45$, $T_p=20.94$, $t_{\mathrm{tot}}=12.0$ crossing $f=1$): relative dipole/accel.\ $(1.6,2.1; 2.5,2.4)\times 10^{-5}$; direct C++ vs Python RK4 $2p^2\,{}^1P^e$ population $7.2049\times 10^{-5}$ vs $7.2048\times 10^{-5}$ (**rel.\ err.\ $1.54\times 10^{-5}$**); all-sector forbidden $z$-parity $\le 1.70\times 10^{-30}$ across all three runs ($3.42\times 10^{-31}$ at $l_{\max}=1,\omega=0.45$ and $2.78\times 10^{-31}$ at $l_{\max}=2,\omega=1.50$).
- $l_{\max}=2, L_{\max}=4$ ($k\le 4$, $\dim=8100$, $\omega=1.50$, complete $1.5$-cycle pulse $t_{\mathrm{tot}}=6.28$): relative dipole/accel.\ $(1.9,1.2; 1.3,1.6)\times 10^{-5}$; direct C++ vs RK4 $2p^2\,{}^1P^e$ population $2.0120\times 10^{-7}$ (**rel.\ err.\ $1.09\times 10^{-5}$**) and $(1,2,L=2,M=+1)$ unnatural-parity population $1.7301\times 10^{-7}$ (**rel.\ err.\ $5.83\times 10^{-6}$**); all-sector forbidden $z$-parity $\le 2.78\times 10^{-31}$.

---

### Major Comment B6 — Formal Lean 4 Scope Gaps (`formal/EllipticalHHGProofs.lean`)
**Resolution:**
Our formal verification suite was expanded from 26 to **50 machine-checked theorems** (Lean 4 v4.35.0 pure `Init` kernel, exit 0, 0 `sorry`, 0 custom `axiom` verified via `#print axioms` on every theorem), closing all three gaps:
1. Added exact $z$-reflection parity invariance for arbitrary Coulomb multipole orders $V_{ee}^{(k)}$ ($k\ge 0$), explicitly proving simultaneous single-electron parity flips for odd $k+q$ (with $k=1,q=0$ witness) and arbitrary interleaved dipole+$V_{ee}^{(k)}$ evolution.
2. Proved discrete frequency-bin Cauchy–Schwarz positive-semidefiniteness ($J_{xx}J_{yy}\ge|J_{xy}|^2$) directly from the bin sum without assuming PSD as a premise, yielding unconditional $|S_1|,|S_2|,|S_3|\le S_0$ and exact chirality reversal $S_3(-\varepsilon)=-S_3(\varepsilon)$.
3. Generalized the uncorrelated one-body dipole DER vanishing selection rule from fixed 3D vectors to arbitrary finite complex orbital dimension $N$, alongside rational cooperative $1/\sqrt{2}$ half-width proofs. Summarized cleanly in plain mathematical prose (zero Lean tokens) in **Main Text p. 2** and **SM Sec. S1.1 & S5**.

---

### Minor Comments B1–B5
- **Minor B1:** Explicitly specified the Hann window $w(t)$, Ehrenfest acceleration $\bm{a}(t)$, and $\Delta q=\pm 0.45$ bin-integrated $S_3/S_0$ in Main Text p. 3, and explicitly bridged Main Text $\alpha_q$ with SM $\beta_q$ in SM Sec. S5.
- **Minor B2:** Renamed the Fourier spectral acceleration in SM Sec. S5 from $\bm{A}(\Omega;\varepsilon)$ to $\bm{\mathcal{A}}(\Omega;\varepsilon)$, eliminating symbol collision with the vector potential $\bm{A}(t)$.
- **Minor B3:** Explicitly defined $I_0^{\mathrm{grid}}\equiv I_{p1}^{\mathrm{grid}}+I_{p2}^{\mathrm{grid}}=-E_0^{\mathrm{grid}}$ in SM Sec. S4.3 & Table S4, and explained the $E_0=0.1600$ vs $0.160141\,\mathrm{a.u.}$ linear-$z$ vs 6D SER offset in SM Sec. S4.1.
- **Minor B4:** Added a clear explanation of non-variational fourth-order finite-difference/Kato cusp discretization at $\Delta r=0.16\,\mathrm{a.u.}$ in SM Sec. S1.2, showing how the $-4.03\,\mathrm{mHa}$ $1s$ cusp offset cancels in $I_{p1}^{\mathrm{grid}}=24.564\text{--}24.571\,\mathrm{eV}$ (within $0.02\,\mathrm{eV}$ of exact He $24.587\,\mathrm{eV}$).
- **Minor B5:** Standardized all Main Text and SM figure legends to **`10.0 pt`** rounded boxes (`fancybox=True`) with uniform row heights, zero overhang, `12.5 pt` colorbar labels, and `>= 11.0 pt` ticks, plus top struts on row 1 of all tables. Also corrected the minor rounding of `293-ch H37 S3/S0` ($\sin^4$) in SM Sec. S4.2 from `+0.30` to `+0.31` (raw `+0.3057`).
