#pragma once

#include "numerov_linalg.hpp"

#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

#ifdef USE_MPI
#include <mpi.h>
#endif

namespace lineshine {

enum class PolMode2e : int {
  ELLIP_XY = 0, // Full 6D (l1, l2, L, M_L) with exact z-parity (l1+l2+M_L even), E=(Ex, Ey, 0)
  LINEAR_Z = 1  // Axisymmetric 5D (l1, l2, L, M_L=0) natural parity, E=(0, 0, Ez) (reference)
};

inline const char* to_string(PolMode2e m) {
  return (m == PolMode2e::LINEAR_Z) ? "linear_z" : "ellip_xy";
}

enum class Gauge2e : int {
  VELOCITY = 0, // Exact 6D velocity gauge A(t).(p1+p2) (default: eliminates large-r [X,Y] truncation artifacts!)
  LENGTH = 1    // Exact 6D length gauge (r1+r2).E(t) (reference / linear comparison)
};

inline const char* to_string(Gauge2e g) {
  return (g == Gauge2e::LENGTH) ? "length" : "velocity";
}

enum class VeeMode {
  LOW_MEM = 0, // O(1)-in-Nr block-(L,M) Horner + Chebyshev/Jacobi with shared M-independent W^(k)
  FULL_TABLE = 1
};

inline const char* to_string(VeeMode m) {
  return (m == VeeMode::FULL_TABLE) ? "table" : "low_mem";
}

enum class RadialMode {
  SYM_1TRANS = 0, // Exact exchange-symmetry single-transpose ADI (50% less MPI_Alltoallv)
  TWO_TRANS = 1   // Reference two-transpose ADI
};

inline const char* to_string(RadialMode m) {
  return (m == RadialMode::TWO_TRANS) ? "two_trans" : "sym_1trans";
}

enum class Pulse2e : int {
  SIN2 = 0,
  TRAPEZOID = 1
};

inline const char* to_string(Pulse2e p) {
  return (p == Pulse2e::TRAPEZOID) ? "trapezoid" : "sin2";
}

struct Channel2eEllip {
  int l1 = 0;
  int l2 = 0;
  int L = 0;
  int M = 0;
};

/// Each V_ee block has fixed (L, M). Because V_ee is an SO(3) scalar, all blocks with the
/// same (L, M mod 2) share ONE tiny M-independent multipole tensor proto_idx in proto_wk_!
struct LMBlock2e {
  int L = 0;
  int M = 0;
  std::size_t offset = 0;
  std::size_t size = 0;
  std::size_t proto_idx = 0;
};

struct SharedMpiHub {
  int size = 1;
  std::mutex mtx;
  std::condition_variable cv;
  int arrived = 0;
  std::uint64_t gen = 0;

  std::vector<double> reduce_buf;
  std::vector<const void*> ptrs_a;
  std::vector<const std::size_t*> ptrs_b;
  const void* bcast_src = nullptr;

  explicit SharedMpiHub(int n_ranks)
      : size(n_ranks),
        ptrs_a(static_cast<std::size_t>(std::max(1, n_ranks)), nullptr),
        ptrs_b(static_cast<std::size_t>(std::max(1, n_ranks)), nullptr) {}

  void barrier() {
    if (size <= 1) return;
    std::unique_lock<std::mutex> lk(mtx);
    const std::uint64_t my_gen = gen;
    if (++arrived == size) {
      arrived = 0;
      ++gen;
      cv.notify_all();
    } else {
      cv.wait(lk, [&] { return gen != my_gen; });
    }
  }
};

struct Comm2e {
  int rank = 0;
  int size = 1;
  SharedMpiHub* hub = nullptr;
#ifdef USE_MPI
  MPI_Comm mpi_comm = MPI_COMM_WORLD;
  bool use_native_mpi = false;
#endif

  static Comm2e world_or_self();

  void barrier() const;
  void allreduce_sum(double* data, int count) const;
  void allreduce_max(double* data, int count) const;
  void bcast_bytes(void* data, std::size_t nbytes, int root) const;
  void alltoallv_cplx(const cplx* sendbuf, const std::size_t* sendcounts,
                      const std::size_t* sdispls, cplx* recvbuf,
                      const std::size_t* recvcounts,
                      const std::size_t* rdispls) const;
};

struct CheckpointMetaEllip {
  std::uint64_t completed_imag_steps = 0;
  std::uint64_t completed_real_steps = 0;
  double current_time = 0.0;
  double imag_final_energy = 0.0;
  double max_unitarity_drift = 0.0;
  int saved_lmax = 0;
  int saved_Lmax = 0;
  int saved_Mmax = 0;
  int saved_pol_mode = 0;
  std::size_t saved_n_chan = 0;
  bool has_phi0 = false;
};

struct Qprop2eEllipConfig {
  std::size_t Nr = 100;
  double dr = 0.16;
  double Z = 2.0;
  int S = 0;                      // 0 = singlet, 1 = triplet
  int lmax = 3;                   // max individual orbital l1, l2
  int Lmax = 4;                   // max total angular momentum L
  int Mmax = -1;                  // max |M_L| (-1 => Lmax; exact SO(3) when Mmax == Lmax)
  int Kmax = -1;                  // max multipole order (-1 => 2*lmax)
  PolMode2e pol_mode = PolMode2e::ELLIP_XY;
  Gauge2e gauge = Gauge2e::VELOCITY;

  double imag_width = 0.0;
  double imag_vmax = 6.0;
  int imag_order = 4;

  // Elliptically polarized laser in xy plane (constant peak intensity I = E0^2):
  //   Ex(t) = E0 / sqrt(1 + eps^2) * f(t) * cos(omega*t + cep)
  //   Ey(t) = E0 * eps / sqrt(1 + eps^2) * f(t) * sin(omega*t + cep)
  // Optional second color (e.g. bicircular omega + 2*omega):
  //   Ex2(t) = E02 / sqrt(1 + eps2^2) * f(t) * cos(omega2*t + cep2)
  //   Ey2(t) = E02 * eps2 / sqrt(1 + eps2^2) * f(t) * sin(omega2*t + cep2)
  Pulse2e pulse = Pulse2e::SIN2;
  double omega = 0.11390838;      // 400 nm
  double E0 = 0.0;
  double ellipticity = 0.0;       // eps in [-1, 1]
  double n_cycles = 8.0;
  double n_ramp = 1.0;
  double cep = 0.0;
  double omega2 = 0.0;
  double E02 = 0.0;
  double ellipticity2 = 0.0;
  double cep2 = 0.0;
  double dt = 0.010;

  std::size_t imag_steps = 0;
  double imag_dt = 0.005;
  int num_threads = 1;

  VeeMode vee_mode = VeeMode::LOW_MEM;
  double vee_scale = 1.0;         // 1.0 = full V_ee, 0.0 = uncorrelated control
  RadialMode radial_mode = RadialMode::SYM_1TRANS;

  std::string save_ckpt_path;
  std::size_t ckpt_every = 0;
  double max_wall_sec = 0.0;
  double core_radius = 10.0;
  int schmidt_k = 16;
  std::size_t ent_every = 160;
  std::size_t vn_every = 320;
};

struct Qprop2eEllipSample {
  double t = 0.0;
  double ax = 0.0;
  double ay = 0.0;
  double az = 0.0;
  double ex = 0.0;
  double ey = 0.0;
  double ez = 0.0;
  double norm = 1.0;
  double energy = 0.0;
  double p_init = 1.0;
  double exch_residual = -1.0;
  double dip_x = 0.0;
  double dip_y = 0.0;
  double dip_z = 0.0;
  double acc_x = 0.0;
  double acc_y = 0.0;
  double acc_z = 0.0;
  double purity = -1.0;
  double s_lin = -1.0;
  double s_vn = -1.0;
  double p_bb = 0.0;
  double p_bi = 0.0;
  double p_ii = 0.0;
};

struct Qprop2eEllipResult {
  double imag_final_energy = 0.0;
  double imag_wall_ms = 0.0;
  double real_wall_ms = 0.0;
  double final_norm = 1.0;
  double final_energy = 0.0;
  double final_exch_residual = 0.0;
  double max_unitarity_drift = 0.0;
  double final_s_lin = 0.0;
  double final_s_vn = 0.0;
  double final_k_eff = 1.0;
  double final_p_bb = 0.0;
  double final_p_bi = 0.0;
  double final_p_ii = 0.0;
  std::size_t real_steps = 0;
  std::size_t start_step = 0;
  std::size_t completed_steps = 0;
  bool stopped_early = false;
  std::size_t vee_aux_bytes = 0;
  std::size_t local_wavefunc_bytes = 0;
  double wall_vee_ms = 0.0;
  double wall_dipole_ms = 0.0;
  double wall_r1_ms = 0.0;
  double wall_r2_ms = 0.0;
  double wall_transpose_ms = 0.0;
  std::vector<Qprop2eEllipSample> trace;
};

class Qprop2eEllipSolver {
 public:
  explicit Qprop2eEllipSolver(const Qprop2eEllipConfig& cfg);
  Qprop2eEllipSolver(const Qprop2eEllipConfig& cfg, const Comm2e& comm);

  const Comm2e& comm() const { return comm_; }
  std::size_t num_channels() const { return channels_.size(); }
  const std::vector<Channel2eEllip>& channels() const { return channels_; }
  const std::vector<LMBlock2e>& lm_blocks() const { return lm_blocks_; }
  std::size_t num_dip_nnz() const { return dip_col_idx_.size(); }

  std::size_t i1_start() const { return i1_start_; }
  std::size_t local_Nr() const { return local_Nr_; }
  std::size_t local_unknowns() const { return channels_.size() * local_Nr_ * cfg_.Nr; }
  std::size_t total_unknowns() const { return channels_.size() * cfg_.Nr * cfg_.Nr; }
  std::size_t vee_aux_bytes() const;
  std::size_t local_wavefunc_bytes() const;

  void init_helium_trial(double Z_eff = 1.6875);
  double norm() const;
  double normalize();
  void symmetrize();
  double exchange_symmetry_residual() const;

  void snapshot_initial_state() { phi0_ = phi_; }
  bool has_initial_snapshot() const { return phi0_.size() == phi_.size() && !phi_.empty(); }

  /// Atomic binary MPI-IO checkpoint save & load.
  /// Supports arbitrary MPI rank count AND expanding Lmax=0, Mmax=0 ground state into full 6D basis!
  void save_checkpoint(const std::string& path, const CheckpointMetaEllip& meta) const;
  CheckpointMetaEllip load_checkpoint(const std::string& path);

  double field_free_energy() const;
  double run_imaginary_time(std::size_t steps, double imag_dt);

  /// Evaluate vector potential (Ax, Ay, Az) and electric field (Ex, Ey, Ez) at time t.
  void eval_vecpot_and_field(double t, double& ax, double& ay, double& az,
                             double& ex, double& ey, double& ez) const;

  /// Evaluate electric field vector (Ex, Ey, Ez) at time t.
  void eval_field(double t, double& ex, double& ey, double& ez) const;

  void step_real_time(double t, double dt);

  Qprop2eEllipResult run_real_time(std::size_t explicit_steps = 0,
                                   std::size_t sample_every = 1,
                                   std::size_t start_step = 0,
                                   double init_max_drift = 0.0,
                                   double imag_energy_for_ckpt = 0.0);

  Qprop2eEllipSample measure(double t, bool with_entanglement = true) const;

  /// Exact 6D distributed single-electron RDM eigenvalues across both z-parity sectors.
  void compute_schmidt_spectrum(int k_per_sector,
                                std::vector<double>& out_lambdas,
                                double& out_svn,
                                double& out_slin_from_schmidt) const;

  std::vector<double> channel_populations() const;

  const std::vector<cplx>& data() const { return phi_; }
  std::vector<cplx>& data() { return phi_; }

  void diff_against(const Qprop2eEllipSolver& other, double& max_abs, double& l2_rel) const;

 private:
  struct VeeThreadScratch {
    std::vector<double> H;
    std::vector<double> Htilde;
    std::vector<double> evals;
    std::vector<double> Q;
    std::vector<cplx> t_prev;
    std::vector<cplx> t_curr;
    std::vector<cplx> t_next;
    std::vector<cplx> acc;
  };

  struct L1MixBlock2e {
    int l_fixed = 0;
    std::vector<std::size_t> chan_idx; // channel indices with l1 == l_fixed (for e2 mix)
    std::vector<int> chan_M;           // M_L of each channel in this block
    std::vector<double> evals;         // real eigenvalues of X2 (or Z2) on this block
    std::vector<double> Q;             // real orthogonal eigenvectors Q[p * sz + k] (row p, mode k)
  };

  void setup_domain_partition();
  void build_channels();
  void precompute_multipole_and_dipole();
  void precompute_velocity_gauge_blocks();
  void transpose_slab(const std::vector<cplx>& src, std::vector<cplx>& dst) const;
  void eval_block_vee_matrix(std::size_t blk_idx, std::size_t i1, std::size_t i2, double* out_V) const;
  void apply_vee_half(bool imag_time, double dt_half);
  void apply_dipole_half(double ex, double ey, double ez, double dt_half);
  void apply_vel_ang_half(double ax, double ay, double az, double dt_half);
  void apply_vel_mix_on_slab(std::vector<cplx>& slab, bool is_e1_on_transposed,
                             double ax, double ay, double az, double dt_sub);
  void apply_radial_r1_sweep(cplx alpha);
  void apply_radial_r2_sweep(cplx alpha);
  void apply_radial_r1r2_symmetric(cplx alpha);
  void apply_radial_r1r2_velocity(cplx alpha, double ax, double ay, double az, double dt_full);
  void build_rdm_sector_slab(int sector_idx,
                             int& out_mult,
                             std::size_t& nmu1_act,
                             std::size_t& nmu2_act,
                             std::vector<cplx>& M_loc) const;

  Qprop2eEllipConfig cfg_;
  Comm2e comm_;

  std::vector<std::size_t> rank_i1_start_;
  std::vector<std::size_t> rank_local_Nr_;
  std::size_t i1_start_ = 0;
  std::size_t local_Nr_ = 0;

  int Mmax_eff_ = 0;
  int Kmax_ = 0;

  std::vector<Channel2eEllip> channels_;
  std::vector<LMBlock2e> lm_blocks_;
  std::size_t max_block_size_ = 1;
  std::vector<int> swap_idx_;
  std::vector<double> swap_sign_;

  // Prototype M-independent multipole tensors: proto_wk_[proto][(k*nB + p)*nB + q]
  // Only at most 2*(Lmax+1) tiny tensors (even-M and odd-M per L) -> < 80 KB total!
  std::vector<std::vector<double>> proto_wk_;

  // Merged sparse CSR for full dipole Hamiltonian:
  //   ELLIP_XY:
  //     q_type == +1 (M_a = M_b - 1): multiplies E_+   = (Ex + i Ey) / sqrt(2)
  //     q_type == -1 (M_a = M_b + 1): multiplies E_+^* = (Ex - i Ey) / sqrt(2)
  //   LINEAR_Z:
  //     q_type ==  0 (M_a = M_b = 0): multiplies Ez
  std::vector<std::size_t> dip_row_ptr_;
  std::vector<std::size_t> dip_col_idx_;
  std::vector<std::int8_t> dip_q_type_;
  std::vector<double> dip_d1_val_;
  std::vector<double> dip_d2_val_;

  // Velocity-gauge angular 1/r skew-symmetric CSR coefficients:
  //   ang_g1_val_[p] = 0.5 * (l1_b*(l1_b+1) - l1_a*(l1_a+1)) * dip_d1_val_[p]
  //   ang_g2_val_[p] = 0.5 * (l2_b*(l2_b+1) - l2_a*(l2_a+1)) * dip_d2_val_[p]
  //   H_ang = (-i) * [ (1/r1) * M_g1 + (1/r2) * M_g2 ]  (strictly Hermitian!)
  std::vector<double> ang_g1_val_;
  std::vector<double> ang_g2_val_;
  double ang_g1_max_ = 0.0;
  double ang_g2_max_ = 0.0;

  // Velocity-gauge radial-derivative blocks grouped by fixed l1 (conserved by e2 operator!)
  // Because M2(t) = |A| * exp(-i theta L_z) * X2 * exp(+i theta L_z), X2 is diagonalized ONCE at t=0!
  std::vector<L1MixBlock2e> mix_blocks_;
  std::size_t max_mix_block_ = 1;
  mutable std::vector<std::vector<cplx>> mix_buf_pool_;

  // Sparse CSR for lower-M half ONLY (q_type == +1 for ELLIP_XY, or upper-tri for LINEAR_Z)
  // used for O(N_chan) fast observable evaluation <x>, <y>, <acc_x>, <acc_y>!
  std::vector<std::size_t> obs_row_ptr_;
  std::vector<std::size_t> obs_col_idx_;
  std::vector<double> obs_d1_val_;
  std::vector<double> obs_d2_val_;

  mutable std::vector<std::vector<double>> dip_bessel_tbl_;

  mutable double prof_vee_ms_ = 0.0;
  mutable double prof_dipole_ms_ = 0.0;
  mutable double prof_r1_ms_ = 0.0;
  mutable double prof_r2_ms_ = 0.0;
  mutable double prof_transpose_ms_ = 0.0;

  std::vector<double> pot1e_real_;
  std::vector<double> pot1e_imag_;

  // Local slab: phi_[ (alpha * local_Nr_ + u1) * Nr + i2 ]
  std::vector<cplx> phi_;
  std::vector<cplx> phi0_;
  mutable std::vector<cplx> phi_T_;
  mutable std::vector<cplx> mpi_scratch_;
  mutable std::vector<TridiagScratch> scr_pool_;
  mutable std::vector<std::vector<cplx>> vec_pool_;
  mutable std::vector<VeeThreadScratch> vee_pool_;
};

} // namespace lineshine
