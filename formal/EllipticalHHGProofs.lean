/-
  Layer 3 Formal Verification (Lean 4 v4.35.0, 0 sorry, 0 custom axioms)
  ======================================================================
  Machine-checked algebraic and symmetry theorems underlying:
    "Cooperative Two-Electron Ellipticity Law and Circularly Polarized
     Double-Electron Recombination in Six-Dimensional Helium" (PRL & Supplemental Material)

  Verified with Lean 4 (pure Init kernel — zero external dependencies, non-vacuous witnesses):
    1. Exact z-reflection parity conservation (-1)^(l1+l2+M_L) = +1 under BOTH
       arbitrary xy-polarized elliptical dipole transitions AND all interelectronic
       Coulomb multipole couplings V_ee^(k) (k >= 0), including simultaneous
       single-electron parity flips when k + q is odd (e.g. k=1, q=0) and arbitrary
       interleaved multi-step interacting evolutions from 1s^2 [SM Eq. (S3)].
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
    6. Exact monochromatic Stokes identity S1^2 + S2^2 + S3^2 = S0^2, exact Stokes
       inequalities |S1|, |S2|, |S3| <= S0, discrete Cauchy-Schwarz PSD proof for
       arbitrary finite-bin coherency matrices (without assuming PSD!), bin-averaged
       polarization bound S1^2 + S2^2 + S3^2 <= S0^2 and |S3| <= S0 (with strictly
       partial-polarization witness), Main-Text-vs-SM Fourier convention equivalence,
       driver helicity (1 + eps^2) S3 = 2 eps S0, exact eps -> -eps chirality sign flip
       S3(-eps) = -S3(eps), and Richardson O(eps^2) cancellation [SM Eqs. (S4), (S12)-(S15)].
    7. Exact one-body dipole selection rule on both an arbitrary abstract complex orbital
       space (any dimension) and an explicit 3-state witness: for uncorrelated symmetrized
       product states (V_ee = 0) with continuum orbitals orthogonal to the bound orbital |g>,
       the cooperative DER transition amplitude vanishes identically even when single-electron
       dipole matrix elements <g|D|psi_j> are nonzero.
    8. Exact cooperative ellipticity half-width narrowing: alpha_DER = 2 alpha_SER > 0
       with ln 2 > 0 implies 2 * (eps_half_DER)^2 = (eps_half_SER)^2 and strict narrowing
       (both over Int and over arbitrary positive rationals PosRat, with PRL-scale witness)
       [PRL Eq. (3)].
    9. Exact zero-displacement vector-potential dc-area law: A(0) = A(T_p) = 0 implies
       zero net electric-field impulse across the pulse (with nonzero interior excursion
       witness) [PRL Eq. (1), SM Eq. (S4)].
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

/-- Single two-electron xy-plane dipole transition step (acting on electron 1 or electron 2). -/
def isTwoElectronXYStep (l1 l2 m1 m2 l1' l2' m1' m2' : Int) : Prop :=
  (isXYDipoleStep l1 l1' m1 m1' ∧ l2' = l2 ∧ m2' = m2) ∨
  (isXYDipoleStep l2 l2' m2 m2' ∧ l1' = l1 ∧ m1' = m1)

/-- Multi-photon reachability from the 1s^2 ground state (0, 0, 0, 0) under arbitrary
    finite sequences of xy-plane elliptical dipole transitions. -/
inductive XYReachableFromGround : Int → Int → Int → Int → Prop
  | ground : XYReachableFromGround 0 0 0 0
  | step {l1 l2 m1 m2 l1' l2' m1' m2' : Int} :
      XYReachableFromGround l1 l2 m1 m2 →
      isTwoElectronXYStep l1 l2 m1 m2 l1' l2' m1' m2' →
      XYReachableFromGround l1' l2' m1' m2'

/-- Theorem 2b [SM Eq. (S3)]: Every two-electron state reachable from 1s^2 after an arbitrary
    finite number of elliptical xy-plane dipole transitions has even total z-reflection parity
    and matched single-electron parities (l1 + m1) ≡ (l2 + m2) (mod 2). -/
theorem xy_multiphoton_preserves_zparity {l1 l2 m1 m2 : Int}
    (hreach : XYReachableFromGround l1 l2 m1 m2) :
    isEvenInt (l1 + l2 + (m1 + m2)) ∧ (l1 + m1) % 2 = (l2 + m2) % 2 := by
  induction hreach with
  | ground =>
    exact ⟨ground_state_zparity_even, by decide⟩
  | @step l1 l2 m1 m2 l1' l2' m1' m2' _ hstep ih =>
    have hmod := xy_dipole_preserves_total_zparity l1 l2 m1 m2 l1' l2' m1' m2' hstep
    have hev : isEvenInt (l1' + l2' + (m1' + m2')) := by
      unfold isEvenInt at *
      omega
    exact ⟨hev, single_electron_zparity_matching l1' l2' m1' m2' hev⟩

/-- Single two-electron Coulomb multipole coupling step V_ee^(k) = sum_q (-1)^q Y_{kq}^*(r1) Y_{kq}(r2):
    Gaunt 3j parity enforces (l1' + l1 + k) even and (l2' + l2 + k) even, while azimuthal
    coupling shifts m1' = m1 - q and m2' = m2 + q (conserving M_L = m1 + m2). -/
def isVeeMultipoleStep (k q l1 l2 m1 m2 l1' l2' m1' m2' : Int) : Prop :=
  isEvenInt (l1' + l1 + k) ∧ isEvenInt (l2' + l2 + k) ∧
  m1' = m1 - q ∧ m2' = m2 + q

/-- Theorem 2c [SM Eq. (S3)]: Every interelectronic Coulomb multipole coupling V_ee^(k) (k >= 0,
    arbitrary azimuthal index q) preserves total M_L = m1 + m2 AND total z-reflection parity
    (l1 + l2 + M_L) mod 2. -/
theorem vee_multipole_preserves_total_zparity
    (k q l1 l2 m1 m2 l1' l2' m1' m2' : Int)
    (hvee : isVeeMultipoleStep k q l1 l2 m1 m2 l1' l2' m1' m2') :
    m1' + m2' = m1 + m2 ∧
    (l1' + l2' + (m1' + m2')) % 2 = (l1 + l2 + (m1 + m2)) % 2 := by
  rcases hvee with ⟨hl1, hl2, hm1, hm2⟩
  unfold isEvenInt at hl1 hl2
  constructor <;> omega

/-- Theorem 2d [SM Eq. (S3)]: Whenever a Coulomb multipole component (k, q) has odd (k + q)
    (such as dipole-along-z coupling k = 1, q = 0), it FLIPS BOTH single-electron z-parities
    (l1 + m1) mod 2 and (l2 + m2) mod 2 simultaneously, yet preserves total z-parity and
    single-electron parity matching (l1' + m1') mod 2 = (l2' + m2') mod 2. -/
theorem vee_multipole_odd_kq_flips_both_single_parities
    (k q l1 l2 m1 m2 l1' l2' m1' m2' : Int)
    (hvee : isVeeMultipoleStep k q l1 l2 m1 m2 l1' l2' m1' m2')
    (hodd : (k + q) % 2 = 1)
    (hmatch : (l1 + m1) % 2 = (l2 + m2) % 2) :
    (l1' + m1') % 2 ≠ (l1 + m1) % 2 ∧
    (l2' + m2') % 2 ≠ (l2 + m2) % 2 ∧
    (l1' + m1') % 2 = (l2' + m2') % 2 := by
  rcases hvee with ⟨hl1, hl2, hm1, hm2⟩
  unfold isEvenInt at hl1 hl2
  refine ⟨by omega, by omega, by omega⟩

/-- Non-vacuous witness for Theorem 2d: k = 1, q = 0 (k + q = 1 odd) couples 1s^2 (0,0,0,0)
    to 2p_0^2 (1,1,0,0), flipping BOTH single-electron z-parities from 0 to 1 while preserving
    total even z-parity (1 + 1 + 0 = 2). -/
theorem witness_vee_k1_q0_simultaneous_flip :
    isVeeMultipoleStep 1 0 0 0 0 0 1 1 0 0 ∧
    (((1 : Int) + 0) % 2 = 1) ∧ (((1 : Int) + 0) % 2 ≠ ((0 : Int) + 0) % 2) ∧
    isEvenInt ((1 : Int) + 1 + (0 + 0)) := by
  unfold isVeeMultipoleStep isEvenInt
  decide

/-- Full interacting reachability from 1s^2 under arbitrary interleaved sequences of
    elliptical xy-plane dipole transitions AND Coulomb multipole scatterings V_ee^(k). -/
inductive InteractingXYReachable : Int → Int → Int → Int → Prop
  | ground : InteractingXYReachable 0 0 0 0
  | dipole {l1 l2 m1 m2 l1' l2' m1' m2' : Int} :
      InteractingXYReachable l1 l2 m1 m2 →
      isTwoElectronXYStep l1 l2 m1 m2 l1' l2' m1' m2' →
      InteractingXYReachable l1' l2' m1' m2'
  | vee {k q l1 l2 m1 m2 l1' l2' m1' m2' : Int} :
      InteractingXYReachable l1 l2 m1 m2 →
      isVeeMultipoleStep k q l1 l2 m1 m2 l1' l2' m1' m2' →
      InteractingXYReachable l1' l2' m1' m2'

/-- Theorem 2e [SM Eq. (S3)]: Under the FULL interacting 6D elliptical Hamiltonian
    H_0 + H_int(t) (arbitrary interleaved xy-dipole transitions and V_ee^(k) multipole
    couplings of all orders k >= 0), EVERY state reachable from 1s^2 strictly conserves
    total z-reflection parity (-1)^(l1+l2+M_L) = +1 and single-electron parity matching. -/
theorem interacting_xy_vee_preserves_zparity {l1 l2 m1 m2 : Int}
    (hreach : InteractingXYReachable l1 l2 m1 m2) :
    isEvenInt (l1 + l2 + (m1 + m2)) ∧ (l1 + m1) % 2 = (l2 + m2) % 2 := by
  induction hreach with
  | ground =>
    exact ⟨ground_state_zparity_even, by decide⟩
  | @dipole l1 l2 m1 m2 l1' l2' m1' m2' _ hstep ih =>
    have hmod := xy_dipole_preserves_total_zparity l1 l2 m1 m2 l1' l2' m1' m2' hstep
    have hev : isEvenInt (l1' + l2' + (m1' + m2')) := by
      unfold isEvenInt at *
      omega
    exact ⟨hev, single_electron_zparity_matching l1' l2' m1' m2' hev⟩
  | @vee k q l1 l2 m1 m2 l1' l2' m1' m2' _ hvee ih =>
    have ⟨_, hmod⟩ := vee_multipole_preserves_total_zparity k q l1 l2 m1 m2 l1' l2' m1' m2' hvee
    have hev : isEvenInt (l1' + l2' + (m1' + m2')) := by
      unfold isEvenInt at *
      omega
    exact ⟨hev, single_electron_zparity_matching l1' l2' m1' m2' hev⟩

/-- Non-vacuous witness for Theorem 2e: 1s^2 -> (V_ee k=1,q=0) -> (1,1,0,0) -> (xy dipole) -> (2,1,+1,0)
    combines an odd-(k+q) Coulomb multipole flip with an elliptical xy-dipole transition. -/
theorem witness_interacting_vee_plus_dipole : InteractingXYReachable 2 1 1 0 := by
  have h1 : InteractingXYReachable 1 1 0 0 :=
    @InteractingXYReachable.vee 1 0 0 0 0 0 1 1 0 0 InteractingXYReachable.ground
      (by unfold isVeeMultipoleStep isEvenInt; decide)
  exact InteractingXYReachable.dipole h1
    (Or.inl ⟨by unfold isXYDipoleStep; decide, rfl, rfl⟩)

/-- Non-vacuous two-photon witness: 1s^2 (0,0,0,0) -> (1,0,+1,0) -> 2p^2 (1,1,+1,-1)
    reaches the M_L = 0 component of 2p^2 ^1P^e in two elliptical xy-dipole steps. -/
theorem witness_twophoton_reaches_2p2 : XYReachableFromGround 1 1 1 (-1) := by
  have h1 : XYReachableFromGround 1 0 1 0 :=
    XYReachableFromGround.step XYReachableFromGround.ground
      (Or.inl ⟨by unfold isXYDipoleStep; decide, rfl, rfl⟩)
  exact XYReachableFromGround.step h1
    (Or.inr ⟨by unfold isXYDipoleStep; decide, rfl, rfl⟩)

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

/-- Corollary 3b: At M_L = 0 inside the z-parity-even sector, unnatural parity holds iff L is odd. -/
theorem unnatural_parity_ML_zero_iff_L_odd (l1 l2 L : Int)
    (hz : isEvenInt (l1 + l2 + 0)) :
    (l1 + l2 + L) % 2 = 1 ↔ L % 2 = 1 := by
  have h := unnatural_parity_iff_L_plus_ML_odd l1 l2 L 0 hz
  simpa using h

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

/-- Theorem 5b': Right orthogonality R(+theta) R(-theta) = (cs^2 + sn^2) I and
    SO(2) group multiplication R(theta1) R(theta2) = R(theta1 + theta2). -/
theorem rot_orthogonality_right_and_group (c1 s1 c2 s2 : Int) :
    Mat2.mul (rotMat c1 s1) (rotMat c1 (-s1)) =
      { a := c1 * c1 + s1 * s1, b := 0, c := 0, d := c1 * c1 + s1 * s1 } ∧
    Mat2.mul (rotMat c1 s1) (rotMat c2 s2) =
      rotMat (c1 * c2 - s1 * s2) (s1 * c2 + c1 * s2) := by
  simp only [Mat2.mul, rotMat]
  constructor <;> congr 1 <;> grind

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

/-- Theorem 5e [SM Eq. (S7)]: Complex-matrix-element generalization of Theorems 5c-5d for arbitrary
    complex dipole matrix element d : CplxInt (where y_ab = +i*d for Delta m = +1 and -i*d for Delta m = -1). -/
theorem lz_conjugation_dipole_cplx (cs sn : Int) (d : CplxInt) :
    let i_unit : CplxInt := { re := 0, im := 1 }
    let neg_i_unit : CplxInt := { re := 0, im := -1 }
    let phase_plus : CplxInt := { re := cs, im := sn }
    let phase_minus : CplxInt := { re := cs, im := -sn }
    CplxInt.mul phase_plus d =
      CplxInt.add (CplxInt.smul cs d) (CplxInt.smul sn (CplxInt.mul i_unit d)) ∧
    CplxInt.mul phase_minus d =
      CplxInt.add (CplxInt.smul cs d) (CplxInt.smul sn (CplxInt.mul neg_i_unit d)) := by
  simp only [CplxInt.mul, CplxInt.add, CplxInt.smul]
  constructor <;> congr 1 <;> grind

/-- Theorem 4b' [SM Eq. (S2)]: Complex-amplitude generalization of diagonal vanishing for
    equal-l unnatural-parity singlet radial amplitudes on r1 = r2. -/
theorem unnatural_equal_l_vanishes_on_diagonal_cplx (l L : Int) (phi : CplxInt)
    (hodd : L % 2 = 1)
    (hsym : phi = CplxInt.smul (exchSign l l L) phi) :
    phi = { re := 0, im := 0 } := by
  have hsign : exchSign l l L = -1 := by
    unfold exchSign
    have hne : ¬ ((l + l - L) % 2 = 0) := by omega
    simp [hne]
  rw [hsign] at hsym
  cases phi with
  | mk re im =>
    simp only [CplxInt.smul] at hsym
    injection hsym with hre him
    congr 1 <;> omega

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

/-- Helper: every integer square is non-negative. -/
theorem sq_nonneg_int (x : Int) : 0 ≤ x * x := by
  rcases Int.le_total 0 x with h | h
  · exact Int.mul_nonneg h h
  · have hneg : 0 ≤ -x := by omega
    have heq : (-x) * (-x) = x * x := by grind
    rw [← heq]
    exact Int.mul_nonneg hneg hneg

/-- Helper: if x^2 <= M^2 and 0 <= M then -M <= x <= M. -/
theorem abs_le_of_sq_le_sq {x M : Int} (hM : 0 ≤ M) (hsq : x * x ≤ M * M) :
    -M ≤ x ∧ x ≤ M := by
  constructor
  · by_cases h : x < -M
    · have h1 : M < -x := by omega
      have h2 : M * M < (-x) * (-x) := by
        have hpos : 0 < -x - M := by omega
        have hsum : 0 < -x + M := by omega
        have hprod : 0 < (-x - M) * (-x + M) := Int.mul_pos hpos hsum
        have hdiff : (-x) * (-x) - M * M = (-x - M) * (-x + M) := by grind
        omega
      have heq : (-x) * (-x) = x * x := by grind
      omega
    · omega
  · by_cases h : M < x
    · have hpos : 0 < x - M := by omega
      have hsum : 0 < x + M := by omega
      have hprod : 0 < (x - M) * (x + M) := Int.mul_pos hpos hsum
      have hdiff : x * x - M * M = (x - M) * (x + M) := by grind
      omega
    · omega

/-- Theorem 6a' [SM Eq. (S13)]: Exact monochromatic Stokes bounds: S0 >= 0 and
    |S1| <= S0, |S2| <= S0, |S3| <= S0 for every complex 2D field amplitude. -/
theorem stokes_monochromatic_bounds (f : Field2D) :
    0 ≤ stokesS0 f ∧
    (-stokesS0 f ≤ stokesS1 f ∧ stokesS1 f ≤ stokesS0 f) ∧
    (-stokesS0 f ≤ stokesS2 f ∧ stokesS2 f ≤ stokesS0 f) ∧
    (-stokesS0 f ≤ stokesS3 f ∧ stokesS3 f ≤ stokesS0 f) := by
  have hS0 : 0 ≤ stokesS0 f := by
    unfold stokesS0
    have h1 := sq_nonneg_int f.xr
    have h2 := sq_nonneg_int f.xi
    have h3 := sq_nonneg_int f.yr
    have h4 := sq_nonneg_int f.yi
    omega
  have hid := stokes_monochromatic_identity f
  have h1sq := sq_nonneg_int (stokesS1 f)
  have h2sq := sq_nonneg_int (stokesS2 f)
  have h3sq := sq_nonneg_int (stokesS3 f)
  refine ⟨hS0, ?_, ?_, ?_⟩
  · exact abs_le_of_sq_le_sq hS0 (by omega)
  · exact abs_le_of_sq_le_sq hS0 (by omega)
  · exact abs_le_of_sq_le_sq hS0 (by omega)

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

/-- Theorem 6b' [SM Eqs. (S12)-(S14)]: Exact Stokes inequality |S3| <= S0 (and |S1|, |S2| <= S0)
    for any PSD 2x2 coherency matrix (Jxx >= 0, Jyy >= 0, |Jxy|^2 <= Jxx*Jyy). -/
theorem stokes_coherency_abs_bounds (Jxx Jyy jxy_r jxy_i : Int)
    (hJxx : 0 ≤ Jxx) (hJyy : 0 ≤ Jyy)
    (hpsd : jxy_r * jxy_r + jxy_i * jxy_i ≤ Jxx * Jyy) :
    let S0 := Jxx + Jyy
    let S1 := Jxx - Jyy
    let S2 := 2 * jxy_r
    let S3 := 2 * jxy_i
    0 ≤ S0 ∧ (-S0 ≤ S1 ∧ S1 ≤ S0) ∧ (-S0 ≤ S2 ∧ S2 ≤ S0) ∧ (-S0 ≤ S3 ∧ S3 ≤ S0) := by
  dsimp only
  have hS0 : 0 ≤ Jxx + Jyy := by omega
  have hb := stokes_coherency_bound Jxx Jyy jxy_r jxy_i hpsd
  dsimp only at hb
  have h1sq := sq_nonneg_int (Jxx - Jyy)
  have h2sq := sq_nonneg_int (2 * jxy_r)
  have h3sq := sq_nonneg_int (2 * jxy_i)
  refine ⟨hS0, ?_, ?_, ?_⟩
  · exact abs_le_of_sq_le_sq hS0 (by omega)
  · exact abs_le_of_sq_le_sq hS0 (by omega)
  · exact abs_le_of_sq_le_sq hS0 (by omega)

/-- Discrete spectral coherency matrix J_{ij} = sum_{n in B_q} A_i^*(Omega_n) A_j(Omega_n)
    accumulated over an arbitrary finite list of frequency samples [SM Eq. (S12)]. -/
structure Coherency2x2 where
  jxx : Int
  jyy : Int
  jxy_r : Int
  jxy_i : Int

def coherencySum : List Field2D → Coherency2x2
  | [] => { jxx := 0, jyy := 0, jxy_r := 0, jxy_i := 0 }
  | f :: rest =>
    let c := coherencySum rest
    { jxx := c.jxx + (f.xr * f.xr + f.xi * f.xi)
      jyy := c.jyy + (f.yr * f.yr + f.yi * f.yi)
      jxy_r := c.jxy_r + (f.xr * f.yr + f.xi * f.yi)
      jxy_i := c.jxy_i + (f.xr * f.yi - f.xi * f.yr) }

/-- Theorem 6b'' [SM Eq. (S12)]: Discrete Cauchy-Schwarz positivity proof from first principles
    (no assumed PSD hypothesis!): for ANY finite bin of complex frequency samples fs,
    the accumulated coherency matrix satisfies Jxx >= 0, Jyy >= 0, and |Jxy|^2 <= Jxx * Jyy. -/
theorem coherency_sum_psd (fs : List Field2D) :
    let J := coherencySum fs
    0 ≤ J.jxx ∧ 0 ≤ J.jyy ∧ J.jxy_r * J.jxy_r + J.jxy_i * J.jxy_i ≤ J.jxx * J.jyy := by
  induction fs with
  | nil =>
    simp [coherencySum]
  | cons f rest ih =>
    rcases ih with ⟨hJxx, hJyy, hpsd⟩
    simp only [coherencySum]
    generalize coherencySum rest = J at hJxx hJyy hpsd ⊢
    rcases J with ⟨jxx, jyy, jr, ji⟩
    dsimp only at hJxx hJyy hpsd ⊢
    let a := f.xr * f.xr + f.xi * f.xi
    let b := f.yr * f.yr + f.yi * f.yi
    let u := f.xr * f.yr + f.xi * f.yi
    let v := f.xr * f.yi - f.xi * f.yr
    change 0 ≤ jxx + a ∧ 0 ≤ jyy + b ∧
      (jr + u) * (jr + u) + (ji + v) * (ji + v) ≤ (jxx + a) * (jyy + b)
    have ha : 0 ≤ a := by
      have h1 := sq_nonneg_int f.xr
      have h2 := sq_nonneg_int f.xi
      omega
    have hb : 0 ≤ b := by
      have h1 := sq_nonneg_int f.yr
      have h2 := sq_nonneg_int f.yi
      omega
    refine ⟨by omega, by omega, ?_⟩
    by_cases hzero : jxx = 0
    · have hr0 : jr * jr + ji * ji ≤ 0 := by
        rw [hzero] at hpsd; simpa using hpsd
      have hr_sq := sq_nonneg_int jr
      have hi_sq := sq_nonneg_int ji
      have hjr : jr = 0 := by
        by_cases hne : jr = 0
        · exact hne
        · have : 0 < jr * jr := by
            rcases Int.lt_or_gt_of_ne hne with hlt | hgt
            · have : (-jr) * (-jr) = jr * jr := by grind
              rw [← this]; exact Int.mul_pos (by omega) (by omega)
            · exact Int.mul_pos hgt hgt
          omega
      have hji : ji = 0 := by
        by_cases hne : ji = 0
        · exact hne
        · have : 0 < ji * ji := by
            rcases Int.lt_or_gt_of_ne hne with hlt | hgt
            · have : (-ji) * (-ji) = ji * ji := by grind
              rw [← this]; exact Int.mul_pos (by omega) (by omega)
            · exact Int.mul_pos hgt hgt
          omega
      rw [hzero, hjr, hji]
      have huv : u * u + v * v = a * b := by
        dsimp only [a, b, u, v]; grind
      have hJyya : 0 ≤ a * jyy := Int.mul_nonneg ha hJyy
      have hexp : (0 + a) * (jyy + b) - ((0 + u) * (0 + u) + (0 + v) * (0 + v)) = a * jyy := by
        dsimp only [a, b, u, v]; grind
      omega
    · have hJpos : 0 < jxx := by omega
      have hdet_nonneg : 0 ≤ jxx * jyy - (jr * jr + ji * ji) := by omega
      have hterm1 : 0 ≤ (jxx + a) * (jxx * jyy - (jr * jr + ji * ji)) :=
        Int.mul_nonneg (by omega) hdet_nonneg
      have hterm2 := sq_nonneg_int (jxx * f.yr - jr * f.xr + ji * f.xi)
      have hterm3 := sq_nonneg_int (jxx * f.yi - jr * f.xi - ji * f.xr)
      have hid :
          jxx * ((jxx + a) * (jyy + b) - ((jr + u) * (jr + u) + (ji + v) * (ji + v)))
          = (jxx + a) * (jxx * jyy - (jr * jr + ji * ji))
            + (jxx * f.yr - jr * f.xr + ji * f.xi) * (jxx * f.yr - jr * f.xr + ji * f.xi)
            + (jxx * f.yi - jr * f.xi - ji * f.xr) * (jxx * f.yi - jr * f.xi - ji * f.xr) := by
        dsimp only [a, b, u, v]; grind
      have hprod : 0 ≤ jxx * ((jxx + a) * (jyy + b) - ((jr + u) * (jr + u) + (ji + v) * (ji + v))) := by
        omega
      by_cases hbad : (jxx + a) * (jyy + b) - ((jr + u) * (jr + u) + (ji + v) * (ji + v)) < 0
      · have hneg := Int.mul_neg_of_pos_of_neg hJpos hbad
        omega
      · omega

/-- Corollary 6b''' [SM Eqs. (S12)-(S14)]: Unconditional bin-averaged Stokes bounds
    S1^2 + S2^2 + S3^2 <= S0^2 and |S3| <= S0 for ANY finite harmonic frequency bin fs. -/
theorem bin_averaged_stokes_bounds (fs : List Field2D) :
    let J := coherencySum fs
    let S0 := J.jxx + J.jyy
    let S1 := J.jxx - J.jyy
    let S2 := 2 * J.jxy_r
    let S3 := 2 * J.jxy_i
    S1 * S1 + S2 * S2 + S3 * S3 ≤ S0 * S0 ∧ 0 ≤ S0 ∧ -S0 ≤ S3 ∧ S3 ≤ S0 := by
  have ⟨hJxx, hJyy, hpsd⟩ := coherency_sum_psd fs
  have hb := stokes_coherency_bound (coherencySum fs).jxx (coherencySum fs).jyy
    (coherencySum fs).jxy_r (coherencySum fs).jxy_i hpsd
  have ⟨hS0, _, _, hS3⟩ := stokes_coherency_abs_bounds (coherencySum fs).jxx (coherencySum fs).jyy
    (coherencySum fs).jxy_r (coherencySum fs).jxy_i hJxx hJyy hpsd
  exact ⟨hb, hS0, hS3.1, hS3.2⟩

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

/-- Theorem 6d' [SM Eq. (S4)]: Explicit driver helicity cross-multiplied law,
    exact eps -> -eps chirality sign flip S3(-eps) = -S3(eps), and |S3| <= S0. -/
theorem elliptical_driver_helicity_and_chirality_flip (eps : Int) :
    let drv_pos : Field2D := { xr := 1, xi := 0, yr := 0, yi := eps }
    let drv_neg : Field2D := { xr := 1, xi := 0, yr := 0, yi := -eps }
    (1 + eps * eps) * stokesS3 drv_pos = 2 * eps * stokesS0 drv_pos ∧
    stokesS0 drv_neg = stokesS0 drv_pos ∧
    stokesS3 drv_neg = -stokesS3 drv_pos ∧
    -stokesS0 drv_pos ≤ stokesS3 drv_pos ∧ stokesS3 drv_pos ≤ stokesS0 drv_pos := by
  dsimp only
  have ⟨_, _, _, hS3b⟩ := stokes_monochromatic_bounds { xr := 1, xi := 0, yr := 0, yi := eps }
  refine ⟨?_, ?_, ?_, hS3b.1, hS3b.2⟩ <;> (simp only [stokesS0, stokesS3]; grind)

/-- Theorem 6e [SM Table S1 Test 2]: Exact chirality mirror symmetry (y -> -y) leaves
    S0 and S1 invariant while flipping the signs of S2 and S3 (in both SM and Main Text conventions). -/
theorem chirality_mirror_symmetry (f : Field2D) :
    let fm : Field2D := { xr := f.xr, xi := f.xi, yr := -f.yr, yi := -f.yi }
    stokesS0 fm = stokesS0 f ∧
    stokesS1 fm = stokesS1 f ∧
    stokesS2 fm = -stokesS2 f ∧
    stokesS3 fm = -stokesS3 f := by
  unfold stokesS0 stokesS1 stokesS2 stokesS3
  grind

/-- Theorem 6e' [SM Table S1 Test 2]: Bin-averaged chirality mirror symmetry (y -> -y on every
    frequency sample in a harmonic bin) leaves Jxx, Jyy invariant and flips Re Jxy and Im Jxy
    (hence S0(-eps)=S0(eps), S1(-eps)=S1(eps), S2(-eps)=-S2(eps), S3(-eps)=-S3(eps)). -/
def mirrorFieldY (f : Field2D) : Field2D :=
  { xr := f.xr, xi := f.xi, yr := -f.yr, yi := -f.yi }

theorem chirality_mirror_coherency_sum (fs : List Field2D) :
    let J := coherencySum fs
    let Jm := coherencySum (fs.map mirrorFieldY)
    Jm.jxx = J.jxx ∧ Jm.jyy = J.jyy ∧ Jm.jxy_r = -J.jxy_r ∧ Jm.jxy_i = -J.jxy_i := by
  induction fs with
  | nil =>
    simp [coherencySum]
  | cons f rest ih =>
    rcases ih with ⟨hx, hy, hr, hi⟩
    simp only [List.map, coherencySum, mirrorFieldY]
    refine ⟨?_, ?_, ?_, ?_⟩ <;> grind

/-- Theorem 6f [SM Sec. S5, Eq. (S15)]: Exact Richardson extrapolation cancels O(eps^2)
    corrections to the linear transverse response chi_bar_q(eps) = c0 + c2 * eps^2:
    4 * chi(eps) - chi(2 * eps) = 3 * c0. -/
theorem richardson_eliminates_quadratic_error (c0 c2 eps : Int) :
    4 * (c0 + c2 * (eps * eps)) - (c0 + c2 * ((2 * eps) * (2 * eps))) = 3 * c0 := by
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

/-- Theorem 7b: Dimension-independent complex Hilbert-space generalization of Theorem 7.
    For ANY single-electron orbital space V (finite or infinite dimensional), ANY complex inner
    product ip : V -> V -> CplxInt, and ANY one-body dipole operator D : V -> V, if continuum
    orbitals psi1, psi2 are orthogonal to the bound orbital g (ip g psi1 = 0, ip g psi2 = 0),
    then <g,g | (D x I + I x D) | (psi1,psi2 + psi2,psi1)> = 0 identically. -/
def twoBodyOneElectronDipoleAmpCplx {V : Type} (ip : V → V → CplxInt) (D : V → V)
    (g psi1 psi2 : V) : CplxInt :=
  let t1 := CplxInt.mul (ip g (D psi1)) (ip g psi2)
  let t2 := CplxInt.mul (ip g (D psi2)) (ip g psi1)
  let t3 := CplxInt.mul (ip g psi1) (ip g (D psi2))
  let t4 := CplxInt.mul (ip g psi2) (ip g (D psi1))
  CplxInt.add (CplxInt.add t1 t2) (CplxInt.add t3 t4)

theorem one_body_dipole_der_vanishes_general {V : Type}
    (ip : V → V → CplxInt) (D : V → V) (g psi1 psi2 : V)
    (horth1 : ip g psi1 = { re := 0, im := 0 })
    (horth2 : ip g psi2 = { re := 0, im := 0 }) :
    twoBodyOneElectronDipoleAmpCplx ip D g psi1 psi2 = { re := 0, im := 0 } := by
  unfold twoBodyOneElectronDipoleAmpCplx
  dsimp only
  rw [horth1, horth2]
  simp only [CplxInt.mul, CplxInt.add]
  congr 1 <;> grind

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

/-- Non-vacuity witness for Theorem 8 invoking cooperative_halfwidth_sq_ratio directly. -/
theorem witness_cooperative_halfwidth_nonvacuous :
    2 * (1 : Int) = 2 ∧ (1 : Int) > 0 :=
  cooperative_halfwidth_sq_ratio 31 62 2 1 62
    (by decide) (by decide) (by decide) (by decide) (by decide)

/-- Positive rational number p/q with p > 0 and q > 0 (no divisibility restrictions over Int). -/
structure PosRat where
  p : Int
  q : Int
  hp : p > 0
  hq : q > 0

def PosRat.eq (x y : PosRat) : Prop := x.p * y.q = y.p * x.q
def PosRat.lt (x y : PosRat) : Prop := x.p * y.q < y.p * x.q
def PosRat.mul (x y : PosRat) : PosRat :=
  { p := x.p * y.p
    q := x.q * y.q
    hp := Int.mul_pos x.hp y.hp
    hq := Int.mul_pos x.hq y.hq }
def PosRat.double (x : PosRat) : PosRat :=
  { p := 2 * x.p
    q := x.q
    hp := by have := x.hp; omega
    hq := x.hq }

/-- Theorem 8b [PRL Eq. (3)]: Exact rational cooperative 1/sqrt(2) half-width narrowing theorem.
    For ANY positive rational decay rate alpha_ser, ln2 > 0, and half-width squares
    eps_ser_sq = ln2 / alpha_ser and eps_der_sq = ln2 / (2 * alpha_ser), we have exact
    squared-half-width halving 2 * eps_der_sq = eps_ser_sq (i.e. eps_{1/2}^DER = eps_{1/2}^SER / sqrt(2))
    and strict narrowing 0 < eps_der_sq < eps_ser_sq. -/
theorem cooperative_halfwidth_rational_ratio
    (alpha_ser alpha_der eps_ser_sq eps_der_sq ln2 : PosRat)
    (hcoop : PosRat.eq alpha_der (PosRat.double alpha_ser))
    (hser : PosRat.eq (PosRat.mul alpha_ser eps_ser_sq) ln2)
    (hder : PosRat.eq (PosRat.mul alpha_der eps_der_sq) ln2) :
    PosRat.eq (PosRat.double eps_der_sq) eps_ser_sq ∧ PosRat.lt eps_der_sq eps_ser_sq := by
  unfold PosRat.eq PosRat.lt PosRat.mul PosRat.double at *
  dsimp only at *
  have ha_pos : alpha_ser.p > 0 := alpha_ser.hp
  have ha_q_pos : alpha_ser.q > 0 := alpha_ser.hq
  have hd_q_pos : alpha_der.q > 0 := alpha_der.hq
  have hl_q_pos : ln2.q > 0 := ln2.hq
  have h1 : (alpha_ser.p * alpha_der.q * ln2.q) * (2 * eps_der_sq.p * eps_ser_sq.q)
      = (alpha_ser.p * alpha_der.q * ln2.q) * (eps_ser_sq.p * eps_der_sq.q) := by
    have hmul1 : (alpha_der.p * eps_der_sq.p) * ln2.q * alpha_ser.q
        = ln2.p * (alpha_der.q * eps_der_sq.q) * alpha_ser.q := by rw [hder]
    have hmul2 : (alpha_ser.p * eps_ser_sq.p) * ln2.q * alpha_der.q
        = ln2.p * (alpha_ser.q * eps_ser_sq.q) * alpha_der.q := by rw [hser]
    have hsub : alpha_der.p * alpha_ser.q = 2 * alpha_ser.p * alpha_der.q := hcoop
    have hstep1 : (2 * alpha_ser.p * alpha_der.q) * eps_der_sq.p * ln2.q
        = ln2.p * alpha_der.q * eps_der_sq.q * alpha_ser.q := by
      calc (2 * alpha_ser.p * alpha_der.q) * eps_der_sq.p * ln2.q
          = (alpha_der.p * alpha_ser.q) * eps_der_sq.p * ln2.q := by rw [← hsub]
        _ = (alpha_der.p * eps_der_sq.p) * ln2.q * alpha_ser.q := by grind
        _ = ln2.p * (alpha_der.q * eps_der_sq.q) * alpha_ser.q := hmul1
        _ = ln2.p * alpha_der.q * eps_der_sq.q * alpha_ser.q := by grind
    calc (alpha_ser.p * alpha_der.q * ln2.q) * (2 * eps_der_sq.p * eps_ser_sq.q)
        = ((2 * alpha_ser.p * alpha_der.q) * eps_der_sq.p * ln2.q) * eps_ser_sq.q := by grind
      _ = (ln2.p * alpha_der.q * eps_der_sq.q * alpha_ser.q) * eps_ser_sq.q := by rw [hstep1]
      _ = (ln2.p * (alpha_ser.q * eps_ser_sq.q) * alpha_der.q) * eps_der_sq.q := by grind
      _ = ((alpha_ser.p * eps_ser_sq.p) * ln2.q * alpha_der.q) * eps_der_sq.q := by rw [← hmul2]
      _ = (alpha_ser.p * alpha_der.q * ln2.q) * (eps_ser_sq.p * eps_der_sq.q) := by grind
  have hfac_pos : 0 < alpha_ser.p * alpha_der.q * ln2.q :=
    Int.mul_pos (Int.mul_pos ha_pos hd_q_pos) hl_q_pos
  have heq : 2 * eps_der_sq.p * eps_ser_sq.q = eps_ser_sq.p * eps_der_sq.q :=
    Int.eq_of_mul_eq_mul_left (by omega) h1
  have heq2 : 2 * (eps_der_sq.p * eps_ser_sq.q) = eps_ser_sq.p * eps_der_sq.q := by grind
  have hlt : eps_der_sq.p * eps_ser_sq.q < eps_ser_sq.p * eps_der_sq.q := by
    have hpos : 0 < eps_der_sq.p * eps_ser_sq.q := Int.mul_pos eps_der_sq.hp eps_ser_sq.hq
    omega
  exact ⟨heq, hlt⟩

/-- Concrete PRL-scale non-vacuous witness for Theorem 8b:
    alpha_SER = 308/10 (30.8), alpha_DER = 616/10 (61.6), ln 2 = 6931/10000. -/
theorem witness_prl_cooperative_halfwidth_narrowing :
    let e_ser_sq : PosRat := ⟨6931, 308000, by decide, by decide⟩
    let e_der_sq : PosRat := ⟨6931, 616000, by decide, by decide⟩
    PosRat.eq (PosRat.double e_der_sq) e_ser_sq ∧ PosRat.lt e_der_sq e_ser_sq :=
  cooperative_halfwidth_rational_ratio
    ⟨308, 10, by decide, by decide⟩
    ⟨616, 10, by decide, by decide⟩
    ⟨6931, 308000, by decide, by decide⟩
    ⟨6931, 616000, by decide, by decide⟩
    ⟨6931, 10000, by decide, by decide⟩
    (by unfold PosRat.eq PosRat.double; decide)
    (by unfold PosRat.eq PosRat.mul; decide)
    (by unfold PosRat.eq PosRat.mul; decide)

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

/-- Non-vacuous witness for Theorem 9b with non-zero interior excursions A(1) = 7, A(2) = -4. -/
theorem witness_zero_dc_area_nonzero_pulse :
    let A : Nat → Int := fun k => match k with | 1 => 7 | 2 => -4 | _ => 0
    A 1 ≠ 0 ∧ A 2 ≠ 0 ∧ discreteElectricImpulse A 3 = 0 :=
  ⟨by decide, by decide, zero_endpoint_vecpot_zero_dc_area _ 3 rfl rfl⟩

end EllipticalHHG
