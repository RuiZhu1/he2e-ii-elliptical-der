# he2e-ii-elliptical-der

**Full-Dimensional (6D) Elliptically Polarized Two-Electron High-Harmonic Generation in Helium** — standalone *Physical Review Letters* (PRL) manuscript, Supplemental Material, C++ 6D velocity-gauge TDSE solver, 2D semiclassical trajectory model, and zero-trust verification suite for cooperative double-electron recombination (DER) in elliptically polarized laser fields.

## Core Physics Results

- **Zero-Free-Parameter Cooperative Ellipticity Law**: Across the correlated DER plateau ($100\text{--}155\,\mathrm{eV}$, exceeding identical-grid $V_{ee}=0$ by median factors of $1.18\times 10^5$ at $\varepsilon=0$ and $1.21\times 10^5$ at $\varepsilon=0.20$), harmonic yields follow $Y_{\mathrm{DER}}(\varepsilon)/Y_{\mathrm{DER}}(0)\approx[Y_{\mathrm{SER}}(\varepsilon)/Y_{\mathrm{SER}}(0)]^2=\exp(-2\alpha_{1\mathrm{e}}\varepsilon^2)$ ($\alpha_{\mathrm{DER}}/\alpha_{\mathrm{SER}}=2.13$), narrowing the ellipticity half-width by roughly $1/\sqrt{2}$ ($0.150\to 0.103$; $\le 0.10$ in the expanded 293-channel $l_{\max}=4$ check).
- **Lateral Coulomb Scattering vs. Universal Kinematics**: Strictly same-basis ($112$-channel) monopole-only ($K_{\max}=0$) controls isolate universal $2\alpha_{\mathrm{SER}}$ kinematic narrowing near the DER cutoff (H45, H47) from lateral ($k\ge 1$) repulsion steepening ($43.0\to 63.9$) and helicity reshaping across the mid-DER shelf (H33–H43), corroborated by coupled 2D classical trajectories.
- **High-Circularity Soft-X-Ray DER**: Noncollinear 2D two-electron returns generate strong circular polarization up to $|S_3|/S_0 = 0.60\text{--}0.73$ ($\varepsilon=0.30$) and $0.86\text{--}0.88$ ($\varepsilon=0.45$).

## Repository Architecture

| Directory | Purpose |
| :--- | :--- |
| `paper/` | APS REVTeX 4.2 PRL manuscript (`manuscript_prl.tex`), Supplemental Material (`supplemental_prl.tex`), verified bibliography (`refs_prl.bib`), and vector PDF figures (`paper/figures/`). |
| `src/`, `include/` | Full-dimensional 6D unitary velocity-gauge helium TDSE solver (MPI + OpenMP, coupled bipolar harmonics, $z$-reflection parity halving, rotational-covariance advection). |
| `scripts/` | Reproducible figure generators, 2D semiclassical trajectory solver, HPC launch scripts, PRL quality gate, and zero-trust verification scripts. |
| `tests/`, `formal/` | 7-test symmetry/cross-code C++ suite, independent uncoupled 6D RK4 ($V_{ee}=1, \varepsilon=0.35$) cross-algorithm audit, and Lean 4 formal proofs of exact algebraic invariants. |
| `results/` | Compact JSON verification summaries and semiclassical predictions. |

## Paper Figure → Reproducible Script Map

| Figure | Description | Reproducible Script |
| :--- | :--- | :--- |
| **Fig. 1** | Physical mechanism schematic: linear ($\varepsilon=0$) vs. elliptical ($\varepsilon>0$) cooperative DER | `scripts/make_fig1_sketch.py` |
| **Fig. 2** | Full-6D elliptical HHG spectra vs. identical-grid $V_{ee}=0$ controls | `scripts/make_prl_figures.py` |
| **Fig. 3** | Cooperative two-electron ellipticity law $Y(\varepsilon)/Y(0)$ and $\alpha$/$\varepsilon_{1/2}$ step | `scripts/make_prl_figures.py` |
| **Fig. 4** | 2D semiclassical lateral Coulomb splitting and harmonic DER circularity $|S_3|/S_0$ | `scripts/make_prl_figures.py` |
| **Figs. S1–S3** | Gauge benchmark, Nyquist stability, basis sensitivity, Stokes diagnostics, and semiclassical yields | `scripts/make_sm_figures.py` |

## Quick Start

```bash
# 1. Regenerate all Main Text and Supplemental Material vector figures
python scripts/make_fig1_sketch.py && python scripts/make_prl_figures.py && python scripts/make_sm_figures.py

# 2. Build PRL manuscript and Supplemental Material PDFs
cd paper && pdflatex manuscript_prl && bibtex manuscript_prl && pdflatex manuscript_prl && pdflatex manuscript_prl
pdflatex supplemental_prl && bibtex supplemental_prl && pdflatex supplemental_prl && pdflatex supplemental_prl

# 3. Run PRL quality gate + zero-trust raw-data audit
cd .. && python scripts/verify_prl_quality.py && python scripts/audit_layer2_raw_to_latex.py
```
