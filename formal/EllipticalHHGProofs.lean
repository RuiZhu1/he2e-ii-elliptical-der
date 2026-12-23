/-
  Layer 3 Formal Verification (Lean 4 v4.35.0, 0 sorry, 0 custom axioms)
  ======================================================================
  Machine-checked algebraic and symmetry theorems underlying:
    "Cooperative Two-Electron Ellipticity Law and Circularly Polarized
     Double-Electron Recombination in Six-Dimensional Helium" (PRL & Supplemental Material)

  Verified with Lean 4 (pure Init kernel — zero external dependencies, non-vacuous witnesses):
    1. Exact z-reflection parity conservation (-1)^(l1+l2+M_L) = +1 under
       arbitrary xy-polarized elliptical dipole transitions [SM Eq. (S3)].
    2. Exact single-electron parity matching (l1+m1) ≡ (l2+m2) (mod 2) across
       every z-parity-even 6D two-electron state [SM Eq. (S3)].
    3. Exact characterization of unnatural-parity channels: a z-parity-even state
       has unnatural parity iff (L + M_L) is odd (proving 2p^2 ^1P^e at L=1, M_L=0
       is symmetry-allowed under elliptical polarization).
    4. Exact singlet exchange symmetry and diagonal vanishing of unnatural-parity
       equal-l radial amplitudes [SM Eq. (S2)].
    5. Exact 2D SO(2) rotational orthogonality R(-theta) R(+theta) = (cos^2+sin^2) I
       and magnetic-sublevel operator conjugation <m_a|exp(-i theta L_z) x exp(+i theta L_z)|m_b>
       = <m_a|cos(theta) x + sin(theta) y|m_b> for velocity-gauge radial advection [SM Eq. (S7)].
    6. Exact monochromatic Stokes identity S1^2 + S2^2 + S3^2 = S0^2, bin-averaged
       coherency polarization bound S1^2 + S2^2 + S3^2 <= S0^2 (with strictly partial-polarization
       witness), Main-Text-vs-SM Fourier convention equivalence, driver helicity
       (1 + eps^2) S3 = 2 eps S0, and chirality mirror symmetry eps -> -eps [SM Eqs. (S4), (S12)-(S14)].
    7. Exact one-body dipole selection rule on an explicit finite-dimensional two-electron
       tensor-product space: for uncorrelated symmetrized product states (V_ee = 0)
       with continuum orbitals orthogonal to the bound orbital |g>, the cooperative DER
       transition amplitude vanishes identically even when single-electron dipole matrix
       elements <g|D|psi_j> are nonzero.
    8. Exact cooperative ellipticity half-width narrowing: alpha_DER = 2 alpha_SER > 0
       with ln 2 > 0 implies 2 * (eps_half_DER)^2 = (eps_half_SER)^2 [PRL Eq. (3)].
    9. Exact zero-displacement vector-potential dc-area law: A(0) = A(T_p) = 0 implies
       zero net electric-field impulse across the pulse [PRL Eq. (1), SM Eq. (S4)].
-/

namespace EllipticalHHG

-- ============================================================================
-- 1. Exact z-reflection parity conservation under xy-plane dipole transitions
-- ============================================================================

/-- Integer parity predicate: true iff n is even. -/
abbrev isEvenInt (n : Int) : Prop := n % 2 = 0

/-- Single-electron xy-plane dipole selection rule:
    x_hat and y_hat couple only delta_l in {-1, +1} and delta_m in {-1, +1}. -/
def isXYDipoleStep (l l' m m' : Int) : Prop :=
  (l' = l + 1 ∨ l' = l - 1) ∧ (m' = m + 1 ∨ m' = m - 1)

/-- Non-vacuity witness for xy-plane dipole transitions (e.g. 1s -> 2p_{+1}). -/
theorem witness_xy_dipole_step : isXYDipoleStep 0 1 0 1 := by
  unfold isXYDipoleStep
  decide

/-- Theorem 1a: Any single-electron xy-plane dipole transition preserves (l + m) mod 2. -/
theorem xy_dipole_preserves_single_zparity (l l' m m' : Int)
    (h : isXYDipoleStep l l' m m') :
    (l' + m') % 2 = (l + m) % 2 := by
  rcases h with ⟨hl | hl, hm | hm⟩ <;> subst hl <;> subst hm <;> omega

/-- Theorem 1b [SM Eq. (S3)]: Any two-electron xy-plane dipole transition
    (acting on electron 1 or electron 2) preserves total z-reflection parity
    (l1 + l2 + M_L) mod 2, where M_L = m1 + m2. -/
theorem xy_dipole_preserves_total_zparity
    (l1 l2 m1 m2 l1' l2' m1' m2' : Int)
    (hstep : (isXYDipoleStep l1 l1' m1 m1' ∧ l2' = l2 ∧ m2' = m2) ∨
             (isXYDipoleStep l2 l2' m2 m2' ∧ l1' = l1 ∧ m1' = m1)) :
    (l1' + l2' + (m1' + m2')) % 2 = (l1 + l2 + (m1 + m2)) % 2 := by
  rcases hstep with ⟨h1, rfl, rfl⟩ | ⟨h2, rfl, rfl⟩
  · have h := xy_dipole_preserves_single_zparity l1 l1' m1 m1' h1
    omega
  · have h := xy_dipole_preserves_single_zparity l2 l2' m2 m2' h2
    omega

/-- Theorem 1c: Ground state 1s^2 (l1=l2=m1=m2=0) has even z-reflection parity (+1). -/
theorem ground_state_zparity_even :
    isEvenInt ((0 : Int) + 0 + (0 + 0)) := by
  decide

/-- Theorem 2 [SM Eq. (S3)]: For every 6D state with even total z-reflection parity,
    the two electrons MUST have identical single-electron z-reflection parity
    (l1 + m1) mod 2 = (l2 + m2) mod 2. -/
theorem single_electron_zparity_matching (l1 l2 m1 m2 : Int)
    (hz : isEvenInt (l1 + l2 + (m1 + m2))) :
    (l1 + m1) % 2 = (l2 + m2) % 2 := by
  omega

-- ============================================================================
-- 2. Natural vs Unnatural Parity Characterization in the z-Parity-Even Sector
-- ============================================================================

/-- Theorem 3: Inside the z-parity-even subspace (l1+l2+M_L even), a coupled channel
    (l1, l2, L, M_L) has unnatural total parity (l1+l2+L odd) iff (L + M_L) is odd. -/
theorem unnatural_parity_iff_L_plus_ML_odd (l1 l2 L M_L : Int)
    (hz : isEvenInt (l1 + l2 + M_L)) :
    (l1 + l2 + L) % 2 = 1 ↔ (L + M_L) % 2 = 1 := by
  omega

/-- Concrete witness: 2p^2 ^1P^e (l1=1, l2=1, L=1, M_L=0) is z-parity-even AND unnatural-parity. -/
theorem witness_2p2_1Pe_allowed_unnatural :
    isEvenInt ((1 : Int) + 1 + 0) ∧ ((1 : Int) + 1 + 1) % 2 = 1 := by
  decide

-- ============================================================================
-- 3. Singlet Exchange Symmetry & Diagonal Vanishing [SM Eq. (S2)]
-- ============================================================================

/-- Exchange sign (-1)^(l1 + l2 - L) as an Int in {-1, +1}. -/
def exchSign (l1 l2 L : Int) : Int :=
  if (l1 + l2 - L) % 2 = 0 then 1 else -1

/-- Theorem 4a: Applying singlet exchange twice restores the original amplitude identically. -/
theorem singlet_exchange_involution (l1 l2 L : Int) (phi : Int) :
    exchSign l2 l1 L * (exchSign l1 l2 L * phi) = phi := by
  unfold exchSign
  have h : (l2 + l1 - L) % 2 = (l1 + l2 - L) % 2 := by
    have : l2 + l1 - L = l1 + l2 - L := by omega
    rw [this]
  rw [h]
  split <;> omega

/-- Theorem 4b: For equal angular momenta l1 = l2 = l with odd L (unnatural parity),
    exchSign l l L = -1, forcing the radial amplitude to vanish on r1 = r2. -/
theorem unnatural_equal_l_vanishes_on_diagonal (l L phi_diag : Int)
    (hodd : L % 2 = 1)
    (hsym : phi_diag = exchSign l l L * phi_diag) :
    phi_diag = 0 := by
  have hsign : exchSign l l L = -1 := by
    unfold exchSign
    have hne : ¬ ((l + l - L) % 2 = 0) := by omega
    simp [hne]
  rw [hsign] at hsym
  omega

-- ============================================================================
-- 4. Exact Rotational Covariance of Velocity-Gauge Radial Advection [SM Eq. (S7)]
-- ============================================================================

/-- 2x2 matrix over Int (polynomial identities over Int hold over any commutative ring). -/
structure Mat2 where
  a : Int
  b : Int
  c : Int
  d : Int
deriving DecidableEq

def Mat2.mul (M N : Mat2) : Mat2 :=
  { a := M.a * N.a + M.b * N.c
    b := M.a * N.b + M.b * N.d
    c := M.c * N.a + M.d * N.c
    d := M.c * N.b + M.d * N.d }

/-- Rotation matrix R(+theta) in the xy plane with (cs, sn) = (cos theta, sin theta). -/
def rotMat (cs sn : Int) : Mat2 :=
  { a := cs, b := -sn, c := sn, d := cs }

/-- Theorem 5a [SM Eq. (S7)]: Universal polynomial orthogonality R(-theta) R(+theta) = (cs^2 + sn^2) I,
    holding for arbitrary (cs, sn) including non-axis Pythagorean triples such as (3, 4, 5). -/
theorem rot_orthogonality_general (cs sn : Int) :
    Mat2.mul (rotMat cs (-sn)) (rotMat cs sn) =
      { a := cs * cs + sn * sn, b := 0, c := 0, d := cs * cs + sn * sn } := by
  simp only [Mat2.mul, rotMat]
  congr 1 <;> grind

/-- Non-axis Pythagorean witness (cos theta = 3/5, sin theta = 4/5) verifying non-trivial rotation. -/
theorem witness_rot_pythagorean_3_4_5 :
    Mat2.mul (rotMat 3 (-4)) (rotMat 3 4) = { a := 25, b := 0, c := 0, d := 25 } := by
  exact rot_orthogonality_general 3 4

/-- Corollary 5b [SM Eq. (S7)]: Normalized SO(2) unitarity R(-theta) R(+theta) = I when cs^2 + sn^2 = 1. -/
theorem rot_unitarity (cs sn : Int) (hunit : cs * cs + sn * sn = 1) :
    Mat2.mul (rotMat cs (-sn)) (rotMat cs sn) = { a := 1, b := 0, c := 0, d := 1 } := by
  rw [rot_orthogonality_general, hunit]

/-- Complex number over Int (or scaled rational coordinates) for exact operator matrix elements. -/
structure CplxInt where
  re : Int
  im : Int
deriving DecidableEq

def CplxInt.mul (z w : CplxInt) : CplxInt :=
  { re := z.re * w.re - z.im * w.im
    im := z.re * w.im + z.im * w.re }

def CplxInt.add (z w : CplxInt) : CplxInt :=
  { re := z.re + w.re, im := z.im + w.im }

def CplxInt.smul (k : Int) (z : CplxInt) : CplxInt :=
  { re := k * z.re, im := k * z.im }

/-- Theorem 5c [SM Eq. (S7)]: Exact magnetic-sublevel operator conjugation for Delta m = +1
    (m_b = m_a + 1, where x = (r_- + r_+)/2 has matrix element x_ab = d and y = i(r_- - r_+)/2
    has matrix element y_ab = i*d, with d = <a|r_-|b>/2).
    Conjugating x by exp(-i theta L_z) on the left and exp(+i theta L_z) on the right multiplies
    the (m_a, m_a + 1) matrix element by exp(+i*(m_b - m_a)*theta) = cos(theta) + i*sin(theta),
    which equals cos(theta)*<a|x|b> + sin(theta)*<a|y|b>. -/
theorem lz_conjugation_dipole_raising (cs sn d : Int) :
    let x_ab : CplxInt := { re := d, im := 0 }
    let y_ab : CplxInt := { re := 0, im := d }
    let phase_plus : CplxInt := { re := cs, im := sn }
    CplxInt.mul phase_plus x_ab =
      CplxInt.add (CplxInt.smul cs x_ab) (CplxInt.smul sn y_ab) := by
  simp only [CplxInt.mul, CplxInt.add, CplxInt.smul]
  congr 1 <;> grind

/-- Theorem 5d [SM Eq. (S7)]: Exact magnetic-sublevel operator conjugation for Delta m = -1
    (m_b = m_a - 1, where x_ab = d and y_ab = -i*d, with d = <a|r_+|b>/2).
    Conjugating x by exp(-i theta L_z) ... exp(+i theta L_z) multiplies the (m_a, m_a - 1)
    element by exp(-i*theta) = cos(theta) - i*sin(theta), matching cos(theta)*<a|x|b> + sin(theta)*<a|y|b>. -/
theorem lz_conjugation_dipole_lowering (cs sn d : Int) :
    let x_ab : CplxInt := { re := d, im := 0 }
    let y_ab : CplxInt := { re := 0, im := -d }
    let phase_minus : CplxInt := { re := cs, im := -sn }
    CplxInt.mul phase_minus x_ab =
      CplxInt.add (CplxInt.smul cs x_ab) (CplxInt.smul sn y_ab) := by
  simp only [CplxInt.mul, CplxInt.add, CplxInt.smul]
  congr 1 <;> grind

-- ============================================================================
-- 5. Exact Stokes Identities, FFT Convention Equivalence & Chirality [SM Eqs. (S12)-(S14)]
-- ============================================================================

/-- Complex amplitude pair (Ax, Ay) represented by real and imaginary parts (SM e^{+i Omega t} convention). -/
structure Field2D where
  xr : Int
  xi : Int
  yr : Int
  yi : Int

def stokesS0 (f : Field2D) : Int := f.xr * f.xr + f.xi * f.xi + f.yr * f.yr + f.yi * f.yi
def stokesS1 (f : Field2D) : Int := f.xr * f.xr + f.xi * f.xi - (f.yr * f.yr + f.yi * f.yi)
def stokesS2 (f : Field2D) : Int := 2 * (f.xr * f.yr + f.xi * f.yi)
def stokesS3 (f : Field2D) : Int := 2 * (f.xr * f.yi - f.xi * f.yr)

/-- Main-Text Stokes definitions using e^{-i Omega t} transform of +a(t):
    S2_main = 2 Re(ax * ay^*), S3_main = 2 Im(ax * ay^*). -/
def stokesS2Main (f : Field2D) : Int := 2 * (f.xr * f.yr + f.xi * f.yi)
def stokesS3Main (f : Field2D) : Int := 2 * (f.xi * f.yr - f.xr * f.yi)

/-- Theorem 6a [SM Eq. (S13)]: Exact Stokes polarization identity for any coherent mode:
    S1^2 + S2^2 + S3^2 = S0^2 (degree of polarization P = 1). -/
theorem stokes_monochromatic_identity (f : Field2D) :
    stokesS1 f * stokesS1 f + stokesS2 f * stokesS2 f + stokesS3 f * stokesS3 f
      = stokesS0 f * stokesS0 f := by
  unfold stokesS0 stokesS1 stokesS2 stokesS3
  grind

/-- Theorem 6b [SM Eqs. (S12)-(S14)]: For any 2x2 Hermitian positive-semidefinite coherency matrix
    (Jxx >= 0, Jyy >= 0, Jxx*Jyy >= |Jxy|^2 = jxy_r^2 + jxy_i^2), the Stokes parameters satisfy
    S1^2 + S2^2 + S3^2 <= S0^2 (hence degree of polarization 0 <= P_q <= 1). -/
theorem stokes_coherency_bound (Jxx Jyy jxy_r jxy_i : Int)
    (hpsd : jxy_r * jxy_r + jxy_i * jxy_i ≤ Jxx * Jyy) :
    let S0 := Jxx + Jyy
    let S1 := Jxx - Jyy
    let S2 := 2 * jxy_r
    let S3 := 2 * jxy_i
    S1 * S1 + S2 * S2 + S3 * S3 ≤ S0 * S0 := by
  dsimp only
  have h1 : (Jxx - Jyy) * (Jxx - Jyy) + (2 * jxy_r) * (2 * jxy_r) + (2 * jxy_i) * (2 * jxy_i)
      - (Jxx + Jyy) * (Jxx + Jyy)
      = 4 * (jxy_r * jxy_r + jxy_i * jxy_i - Jxx * Jyy) := by
    grind
  omega

/-- Non-vacuity witness for partially polarized harmonic bins (0 < S1^2+S2^2+S3^2 < S0^2):
    Jxx = 5, Jyy = 5, Jxy = 3 + 2i (|Jxy|^2 = 13 < 25 = Jxx*Jyy) gives S1^2+S2^2+S3^2 = 52 < 100 = S0^2. -/
theorem witness_partial_polarization_coherency :
    ((3 : Int) * 3 + 2 * 2 ≤ 5 * 5) ∧
    ((5 - 5) * (5 - 5) + (2 * 3) * (2 * 3) + (2 * 2) * (2 * 2) < (5 + 5) * (5 + 5)) := by
  decide

/-- Theorem 6c [Main Text vs SM Eq. (S13)]: Exact Fourier convention equivalence.
    If f_main = int w(t) a(t) e^{-i Omega t} dt and f_sm = int w(t) [-a(t)] e^{+i Omega t} dt = -conj(f_main),
    then all four Stokes parameters (S0, S1, S2, S3) are identically equal in both magnitude and sign. -/
theorem stokes_main_sm_convention_equivalence (f_main : Field2D) :
    let f_sm : Field2D := { xr := -f_main.xr, xi := f_main.xi, yr := -f_main.yr, yi := f_main.yi }
    stokesS0 f_sm = stokesS0 f_main ∧
    stokesS1 f_sm = stokesS1 f_main ∧
    stokesS2 f_sm = stokesS2Main f_main ∧
    stokesS3 f_sm = stokesS3Main f_main := by
  unfold stokesS0 stokesS1 stokesS2 stokesS3 stokesS2Main stokesS3Main
  grind

/-- Theorem 6d [SM Eq. (S4)]: Exact driver helicity relation for E_x(t) = cos(wt), E_y(t) = eps*sin(wt)
    (e^{+i wt} mode amplitude A_x = 1, A_y = +i*eps):
    S0 = 1 + eps^2 and S3 = +2 * eps, hence (1 + eps^2) * S3 = 2 * eps * S0. -/
theorem elliptical_driver_helicity (eps : Int) :
    let drv : Field2D := { xr := 1, xi := 0, yr := 0, yi := eps }
    stokesS0 drv = 1 + eps * eps ∧ stokesS3 drv = 2 * eps := by
  unfold stokesS0 stokesS3
  grind

/-- Theorem 6e [SM Table S1 Test 2]: Exact chirality mirror symmetry (y -> -y) leaves
    S0 and S1 invariant while flipping the signs of S2 and S3. -/
theorem chirality_mirror_symmetry (f : Field2D) :
    let fm : Field2D := { xr := f.xr, xi := f.xi, yr := -f.yr, yi := -f.yi }
    stokesS0 fm = stokesS0 f ∧
    stokesS1 fm = stokesS1 f ∧
    stokesS2 fm = -stokesS2 f ∧
    stokesS3 fm = -stokesS3 f := by
  unfold stokesS0 stokesS1 stokesS2 stokesS3
  grind

-- ============================================================================
-- 6. One-Body Dipole Selection Rule on Explicit Two-Electron Space (V_ee = 0)
-- ============================================================================

/-- 3-state single-electron orbital space (bound state + two continuum modes). -/
structure Vec3 where
  v0 : Int
  v1 : Int
  v2 : Int

def dot3 (u v : Vec3) : Int := u.v0 * v.v0 + u.v1 * v.v1 + u.v2 * v.v2

/-- 3x3 single-electron dipole operator matrix D. -/
structure Mat3 where
  r0 : Vec3
  r1 : Vec3
  r2 : Vec3

def applyMat3 (D : Mat3) (v : Vec3) : Vec3 :=
  { v0 := dot3 D.r0 v, v1 := dot3 D.r1 v, v2 := dot3 D.r2 v }

/-- Two-electron transition amplitude <g, g | (D x I + I x D) | Psi_sym>
    where |Psi_sym> = |psi1, psi2> + |psi2, psi1> is a spatially symmetric singlet product state,
    expanded directly across all tensor-product basis indices (i, j) in {0, 1, 2}^2. -/
def twoBodyOneElectronDipoleAmp (g : Vec3) (D : Mat3) (psi1 psi2 : Vec3) : Int :=
  let d_psi1 := applyMat3 D psi1
  let d_psi2 := applyMat3 D psi2
  -- <g,g | (D x I)(|psi1,psi2> + |psi2,psi1>)> + <g,g | (I x D)(|psi1,psi2> + |psi2,psi1>)>
  (dot3 g d_psi1 * dot3 g psi2 + dot3 g d_psi2 * dot3 g psi1) +
  (dot3 g psi1 * dot3 g d_psi2 + dot3 g psi2 * dot3 g d_psi1)

/-- Theorem 7: For ANY single-electron dipole operator D and ANY uncorrelated singlet two-electron
    state |psi1>|psi2> + |psi2>|psi1> whose continuum orbitals are orthogonal to the bound orbital |g>
    (<g|psi1> = 0 and <g|psi2> = 0), the two-electron recombination amplitude into |g>|g> under the
    one-body dipole operator D_1 + D_2 vanishes identically. -/
theorem one_body_dipole_der_vanishes
    (g : Vec3) (D : Mat3) (psi1 psi2 : Vec3)
    (horth1 : dot3 g psi1 = 0)
    (horth2 : dot3 g psi2 = 0) :
    twoBodyOneElectronDipoleAmp g D psi1 psi2 = 0 := by
  unfold twoBodyOneElectronDipoleAmp
  dsimp only
  rw [horth1, horth2]
  simp

/-- Non-vacuity witness for Theorem 7: |g> = (1,0,0), |psi1> = (0,1,0), |psi2> = (0,0,1)
    with non-zero single-electron SER dipole couplings <g|D|psi1> = 5 != 0 and <g|D|psi2> = 7 != 0,
    yet the uncorrelated two-electron DER amplitude into |g>|g> is strictly zero. -/
theorem witness_active_ser_yet_zero_uncorrelated_der :
    let g : Vec3 := { v0 := 1, v1 := 0, v2 := 0 }
    let psi1 : Vec3 := { v0 := 0, v1 := 1, v2 := 0 }
    let psi2 : Vec3 := { v0 := 0, v1 := 0, v2 := 1 }
    let D : Mat3 := { r0 := { v0 := 0, v1 := 5, v2 := 7 },
                      r1 := { v0 := 5, v1 := 0, v2 := 0 },
                      r2 := { v0 := 7, v1 := 0, v2 := 0 } }
    dot3 g psi1 = 0 ∧ dot3 g psi2 = 0 ∧
    dot3 g (applyMat3 D psi1) = 5 ∧ dot3 g (applyMat3 D psi2) = 7 ∧
    twoBodyOneElectronDipoleAmp g D psi1 psi2 = 0 := by
  decide

-- ============================================================================
-- 7. Cooperative Two-Electron Half-Width Narrowing [PRL Eq. (3)]
-- ============================================================================

/-- Theorem 8 [PRL Eq. (3)]: Under the zero-free-parameter cooperative law alpha_DER = 2 * alpha_SER,
    if alpha_SER * eps1_sq = ln2 and alpha_DER * eps2_sq = ln2 (with alpha_SER > 0 and ln2 > 0),
    then 2 * eps2_sq = eps1_sq > 0 (equivalently eps_{1/2}^DER = eps_{1/2}^SER / sqrt(2)). -/
theorem cooperative_halfwidth_sq_ratio
    (alpha_ser alpha_der eps_ser_sq eps_der_sq ln2 : Int)
    (hpos : alpha_ser > 0)
    (hln2 : ln2 > 0)
    (hcoop : alpha_der = 2 * alpha_ser)
    (hser : alpha_ser * eps_ser_sq = ln2)
    (hder : alpha_der * eps_der_sq = ln2) :
    2 * eps_der_sq = eps_ser_sq ∧ eps_der_sq > 0 := by
  rw [hcoop] at hder
  have heq : alpha_ser * (2 * eps_der_sq) = alpha_ser * eps_ser_sq := by
    calc alpha_ser * (2 * eps_der_sq)
        = (2 * alpha_ser) * eps_der_sq := by grind
      _ = ln2 := hder
      _ = alpha_ser * eps_ser_sq := hser.symm
  have hne : alpha_ser ≠ 0 := by omega
  have hratio : 2 * eps_der_sq = eps_ser_sq := Int.eq_of_mul_eq_mul_left hne heq
  have hpos_der : eps_der_sq > 0 := by
    by_cases hle : eps_der_sq ≤ 0
    · have : (2 * alpha_ser) * eps_der_sq ≤ 0 := Int.mul_nonpos_of_nonneg_of_nonpos (by omega) hle
      omega
    · omega
  exact ⟨hratio, hpos_der⟩

/-- Non-vacuity witness for Theorem 8 (scaled integer units: alpha_SER = 31, alpha_DER = 62, ln2 = 62). -/
theorem witness_cooperative_halfwidth_nonvacuous :
    2 * (1 : Int) = 2 ∧ (31 : Int) > 0 ∧ (62 : Int) > 0 ∧
    (62 : Int) = 2 * 31 ∧ (31 : Int) * 2 = 62 ∧ (62 : Int) * 1 = 62 := by
  decide

-- ============================================================================
-- 8. Zero-Displacement Vector Potential Implies Zero Net DC Pulse Area [PRL Eq. (1), SM Eq. (S4)]
-- ============================================================================

/-- Discrete electric-field impulse sum_{k=0}^{n-1} (A(k) - A(k+1)) for E = -dA/dt. -/
def discreteElectricImpulse (A : Nat → Int) : Nat → Int
  | 0 => 0
  | n + 1 => discreteElectricImpulse A n + (A n - A (n + 1))

/-- Lemma 9a: Exact telescoping identity sum_{k=0}^{n-1} (A(k) - A(k+1)) = A(0) - A(n). -/
theorem discrete_impulse_telescopes (A : Nat → Int) (n : Nat) :
    discreteElectricImpulse A n = A 0 - A n := by
  induction n with
  | zero =>
    unfold discreteElectricImpulse
    omega
  | succ k ih =>
    unfold discreteElectricImpulse
    rw [ih]
    omega

/-- Theorem 9b [PRL Eq. (1), SM Eq. (S4)]: Any pulse defined through a vector potential A(t)
    with vanishing endpoints A(0) = 0 and A(N) = 0 carries identically zero net electric-field area,
    even for non-zero interior excursions A(k) != 0. -/
theorem zero_endpoint_vecpot_zero_dc_area (A : Nat → Int) (N : Nat)
    (h0 : A 0 = 0) (hN : A N = 0) :
    discreteElectricImpulse A N = 0 := by
  rw [discrete_impulse_telescopes, h0, hN]
  decide

end EllipticalHHG
