#include "qprop2e_ellip.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <iomanip>
#include <limits>
#include <stdexcept>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace lineshine {

namespace {
constexpr char CKPT_MAGIC[8] = {'L', 'S', '6', 'D', 'E', 'L', 'I', 'P'};
constexpr std::uint32_t CKPT_VERSION = 2;
constexpr std::size_t CKPT_HEADER_BYTES = 128;

struct PackedCkptHeader {
  char magic[8];
  std::uint32_t version;
  std::uint32_t flags;
  std::uint64_t Nr;
  double dr;
  double Z;
  std::int32_t S;
  std::int32_t lmax;
  std::int32_t Lmax;
  std::int32_t Mmax;
  std::int32_t Kmax;
  std::int32_t pol_mode;
  std::uint64_t n_chan;
  std::uint64_t completed_imag_steps;
  std::uint64_t completed_real_steps;
  double current_time;
  double imag_final_energy;
  double max_unitarity_drift;
  char reserved[16];
};
static_assert(sizeof(PackedCkptHeader) == CKPT_HEADER_BYTES,
              "PackedCkptHeader must be exactly 128 bytes");

struct PackedChan {
  std::int32_t l1;
  std::int32_t l2;
  std::int32_t L;
  std::int32_t M;
};
static_assert(sizeof(PackedChan) == 16, "PackedChan must be 16 bytes");
} // namespace

// ============================================================================
// Comm2e Collective Implementations
// ============================================================================

Comm2e Comm2e::world_or_self() {
  Comm2e c;
#ifdef USE_MPI
  int initialized = 0;
  MPI_Initialized(&initialized);
  if (initialized) {
    c.use_native_mpi = true;
    c.mpi_comm = MPI_COMM_WORLD;
    MPI_Comm_rank(MPI_COMM_WORLD, &c.rank);
    MPI_Comm_size(MPI_COMM_WORLD, &c.size);
  }
#endif
  return c;
}

void Comm2e::barrier() const {
  if (size <= 1) return;
  if (hub != nullptr) {
    hub->barrier();
    return;
  }
#ifdef USE_MPI
  if (use_native_mpi) MPI_Barrier(mpi_comm);
#endif
}

void Comm2e::allreduce_sum(double* data, int count) const {
  if (size <= 1 || count <= 0) return;
  if (hub != nullptr) {
    const std::size_t cnt = static_cast<std::size_t>(count);
    const std::size_t sz = static_cast<std::size_t>(size);
    if (rank == 0) hub->reduce_buf.resize(sz * cnt);
    hub->barrier();
    std::copy(data, data + cnt, &hub->reduce_buf[static_cast<std::size_t>(rank) * cnt]);
    hub->barrier();
    for (std::size_t k = 0; k < cnt; ++k) {
      double acc = 0.0;
      for (std::size_t r = 0; r < sz; ++r) acc += hub->reduce_buf[r * cnt + k];
      data[k] = acc;
    }
    hub->barrier();
    return;
  }
#ifdef USE_MPI
  if (use_native_mpi) {
    MPI_Allreduce(MPI_IN_PLACE, data, count, MPI_DOUBLE, MPI_SUM, mpi_comm);
  }
#endif
}

void Comm2e::allreduce_max(double* data, int count) const {
  if (size <= 1 || count <= 0) return;
  if (hub != nullptr) {
    const std::size_t cnt = static_cast<std::size_t>(count);
    const std::size_t sz = static_cast<std::size_t>(size);
    if (rank == 0) hub->reduce_buf.resize(sz * cnt);
    hub->barrier();
    std::copy(data, data + cnt, &hub->reduce_buf[static_cast<std::size_t>(rank) * cnt]);
    hub->barrier();
    for (std::size_t k = 0; k < cnt; ++k) {
      double mx = hub->reduce_buf[k];
      for (std::size_t r = 1; r < sz; ++r) mx = std::max(mx, hub->reduce_buf[r * cnt + k]);
      data[k] = mx;
    }
    hub->barrier();
    return;
  }
#ifdef USE_MPI
  if (use_native_mpi) {
    MPI_Allreduce(MPI_IN_PLACE, data, count, MPI_DOUBLE, MPI_MAX, mpi_comm);
  }
#endif
}

void Comm2e::bcast_bytes(void* data, std::size_t nbytes, int root) const {
  if (size <= 1 || nbytes == 0) return;
  if (hub != nullptr) {
    if (rank == root) hub->bcast_src = data;
    hub->barrier();
    if (rank != root) std::memcpy(data, hub->bcast_src, nbytes);
    hub->barrier();
    return;
  }
#ifdef USE_MPI
  if (use_native_mpi) {
    char* ptr = static_cast<char*>(data);
    std::size_t rem = nbytes;
    constexpr std::size_t kMaxChunk = 1ULL << 30;
    while (rem > 0) {
      const int chunk = static_cast<int>(std::min(rem, kMaxChunk));
      MPI_Bcast(ptr, chunk, MPI_BYTE, root, mpi_comm);
      ptr += chunk;
      rem -= static_cast<std::size_t>(chunk);
    }
  }
#endif
}

void Comm2e::alltoallv_cplx(const cplx* sendbuf, const std::size_t* sendcounts,
                            const std::size_t* sdispls, cplx* recvbuf,
                            const std::size_t* recvcounts,
                            const std::size_t* rdispls) const {
  if (size <= 1) {
    if (sendcounts[0] > 0 && sendbuf + sdispls[0] != recvbuf + rdispls[0]) {
      std::copy(sendbuf + sdispls[0], sendbuf + sdispls[0] + sendcounts[0],
                recvbuf + rdispls[0]);
    }
    return;
  }
  if (hub != nullptr) {
    hub->ptrs_a[static_cast<std::size_t>(rank)] = sendbuf;
    hub->ptrs_b[static_cast<std::size_t>(rank)] = sdispls;
    hub->barrier();
    for (int src = 0; src < size; ++src) {
      const std::size_t cnt = recvcounts[static_cast<std::size_t>(src)];
      if (cnt > 0) {
        const cplx* sptr =
            static_cast<const cplx*>(hub->ptrs_a[static_cast<std::size_t>(src)]) +
            hub->ptrs_b[static_cast<std::size_t>(src)][static_cast<std::size_t>(rank)];
        std::copy(sptr, sptr + cnt, recvbuf + rdispls[static_cast<std::size_t>(src)]);
      }
    }
    hub->barrier();
    return;
  }
#ifdef USE_MPI
  if (use_native_mpi) {
    const std::size_t sz = static_cast<std::size_t>(size);
    bool fits_int32 = true;
    constexpr std::size_t kMaxDoublesInt =
        static_cast<std::size_t>(std::numeric_limits<int>::max());
    for (std::size_t r = 0; r < sz; ++r) {
      if (2 * (sdispls[r] + sendcounts[r]) > kMaxDoublesInt ||
          2 * (rdispls[r] + recvcounts[r]) > kMaxDoublesInt) {
        fits_int32 = false;
        break;
      }
    }
    if (fits_int32) {
      std::vector<int> sc(sz), sd(sz), rc(sz), rd(sz);
      for (std::size_t r = 0; r < sz; ++r) {
        sc[r] = static_cast<int>(2 * sendcounts[r]);
        sd[r] = static_cast<int>(2 * sdispls[r]);
        rc[r] = static_cast<int>(2 * recvcounts[r]);
        rd[r] = static_cast<int>(2 * rdispls[r]);
      }
      MPI_Alltoallv(reinterpret_cast<const double*>(sendbuf), sc.data(), sd.data(),
                    MPI_DOUBLE, reinterpret_cast<double*>(recvbuf), rc.data(),
                    rd.data(), MPI_DOUBLE, mpi_comm);
    } else {
      constexpr std::size_t kMaxCplxChunk = 1ULL << 28;
      for (int step = 0; step < size; ++step) {
        const int dst = (rank + step) % size;
        const int src = (rank - step + size) % size;
        const cplx* sp = sendbuf + sdispls[static_cast<std::size_t>(dst)];
        cplx* rp = recvbuf + rdispls[static_cast<std::size_t>(src)];
        std::size_t s_rem = sendcounts[static_cast<std::size_t>(dst)];
        std::size_t r_rem = recvcounts[static_cast<std::size_t>(src)];
        if (dst == rank) {
          if (s_rem > 0 && sp != rp) std::copy(sp, sp + s_rem, rp);
          continue;
        }
        while (s_rem > 0 || r_rem > 0) {
          const std::size_t s_now = std::min(s_rem, kMaxCplxChunk);
          const std::size_t r_now = std::min(r_rem, kMaxCplxChunk);
          MPI_Sendrecv(reinterpret_cast<const double*>(sp), static_cast<int>(2 * s_now),
                       MPI_DOUBLE, dst, 42,
                       reinterpret_cast<double*>(rp), static_cast<int>(2 * r_now),
                       MPI_DOUBLE, src, 42, mpi_comm, MPI_STATUS_IGNORE);
          sp += s_now;
          rp += r_now;
          s_rem -= s_now;
          r_rem -= r_now;
        }
      }
    }
  }
#endif
}

// ============================================================================
// Qprop2eEllipSolver Construction & Precomputation
// ============================================================================

Qprop2eEllipSolver::Qprop2eEllipSolver(const Qprop2eEllipConfig& cfg)
    : Qprop2eEllipSolver(cfg, Comm2e::world_or_self()) {}

Qprop2eEllipSolver::Qprop2eEllipSolver(const Qprop2eEllipConfig& cfg, const Comm2e& comm)
    : cfg_(cfg), comm_(comm) {
  if (cfg_.Nr == 0 || cfg_.lmax < 0 || cfg_.Lmax < 0) {
    throw std::invalid_argument("Invalid Nr, lmax, or Lmax for Qprop2eEllipSolver");
  }
  if (cfg_.S != 0 && cfg_.S != 1) {
    throw std::invalid_argument("Total spin S must be 0 or 1");
  }
  if (comm_.size < 1 || comm_.rank < 0 || comm_.rank >= comm_.size) {
    throw std::invalid_argument("Invalid MPI communicator rank/size");
  }
  Kmax_ = (cfg_.Kmax >= 0) ? cfg_.Kmax : (2 * cfg_.lmax);
  if (cfg_.pol_mode == PolMode2e::LINEAR_Z) {
    Mmax_eff_ = 0;
  } else {
    Mmax_eff_ = (cfg_.Mmax >= 0) ? std::min(cfg_.Mmax, cfg_.Lmax) : cfg_.Lmax;
  }

  setup_domain_partition();
  build_channels();
  precompute_multipole_and_dipole();
  if (cfg_.gauge == Gauge2e::VELOCITY) {
    precompute_velocity_gauge_blocks();
  }

  const std::size_t Nr = cfg_.Nr;
  const std::size_t n_l = static_cast<std::size_t>(cfg_.lmax + 1);
  pot1e_real_.resize(n_l * Nr);
  pot1e_imag_.assign(Nr, 0.0);

  const double Rmax = static_cast<double>(Nr) * cfg_.dr;
  const double Wim = cfg_.imag_width;
  const double Rim = Rmax - Wim;

  for (std::size_t i = 0; i < Nr; ++i) {
    const double r = static_cast<double>(i + 1) * cfg_.dr;
    const double U = -cfg_.Z / r;
    const double inv_2r2 = 0.5 / (r * r);
    if (Wim > 0.0 && r > Rim) {
      const double ratio = std::min(1.0, (r - Rim) / Wim);
      pot1e_imag_[i] = -cfg_.imag_vmax * cap_power(ratio, cfg_.imag_order);
    }
    for (int l = 0; l <= cfg_.lmax; ++l) {
      const double ld = static_cast<double>(l);
      pot1e_real_[static_cast<std::size_t>(l) * Nr + i] = U + ld * (ld + 1.0) * inv_2r2;
    }
  }

  const std::size_t loc_sz = channels_.size() * local_Nr_ * Nr;
  phi_.assign(loc_sz, cplx(0.0, 0.0));
  phi_T_.assign(loc_sz, cplx(0.0, 0.0));
  if (comm_.size > 1) {
    mpi_scratch_.assign(loc_sz, cplx(0.0, 0.0));
  }

  const std::size_t n_t = static_cast<std::size_t>(std::max(1, cfg_.num_threads));
  scr_pool_.resize(n_t);
  for (auto& s : scr_pool_) s.ensure(Nr);
  vec_pool_.assign(n_t, std::vector<cplx>(4 * channels_.size(), cplx(0.0, 0.0)));
  dip_bessel_tbl_.resize(2 * Nr);
  if (cfg_.gauge == Gauge2e::VELOCITY) {
    mix_buf_pool_.assign(n_t, std::vector<cplx>(2 * max_mix_block_ * Nr, cplx(0.0, 0.0)));
  }

  vee_pool_.resize(n_t);
  for (auto& vs : vee_pool_) {
    vs.H.assign(max_block_size_ * max_block_size_, 0.0);
    vs.Htilde.assign(max_block_size_ * max_block_size_, 0.0);
    vs.evals.assign(max_block_size_, 0.0);
    vs.Q.assign(max_block_size_ * max_block_size_, 0.0);
    vs.t_prev.assign(max_block_size_, cplx(0.0, 0.0));
    vs.t_curr.assign(max_block_size_, cplx(0.0, 0.0));
    vs.t_next.assign(max_block_size_, cplx(0.0, 0.0));
    vs.acc.assign(max_block_size_, cplx(0.0, 0.0));
  }
}

void Qprop2eEllipSolver::setup_domain_partition() {
  const std::size_t P = static_cast<std::size_t>(comm_.size);
  rank_i1_start_.resize(P);
  rank_local_Nr_.resize(P);
  const std::size_t base = cfg_.Nr / P;
  const std::size_t rem = cfg_.Nr % P;
  std::size_t cur = 0;
  for (std::size_t r = 0; r < P; ++r) {
    const std::size_t sz = base + (r < rem ? 1 : 0);
    rank_i1_start_[r] = cur;
    rank_local_Nr_[r] = sz;
    cur += sz;
  }
  i1_start_ = rank_i1_start_[static_cast<std::size_t>(comm_.rank)];
  local_Nr_ = rank_local_Nr_[static_cast<std::size_t>(comm_.rank)];
}

void Qprop2eEllipSolver::build_channels() {
  channels_.clear();
  lm_blocks_.clear();
  proto_wk_.clear();
  max_block_size_ = 1;

  // Group channels by (L, M_parity, M) so blocks sharing the same (L, M_parity) are contiguous
  // in lm_blocks_ and share ONE single prototype multipole matrix proto_wk_[proto_idx]!
  for (int L = 0; L <= cfg_.Lmax; ++L) {
    if (cfg_.pol_mode == PolMode2e::LINEAR_Z) {
      const std::size_t start = channels_.size();
      for (int l1 = 0; l1 <= cfg_.lmax; ++l1) {
        for (int l2 = 0; l2 <= cfg_.lmax; ++l2) {
          if (L < std::abs(l1 - l2) || L > l1 + l2) continue;
          if (((l1 + l2 + L) & 1) != 0) continue; // natural parity for linear z
          channels_.push_back(Channel2eEllip{l1, l2, L, 0});
        }
      }
      const std::size_t sz = channels_.size() - start;
      if (sz > 0) {
        const std::size_t pidx = proto_wk_.size();
        proto_wk_.emplace_back();
        lm_blocks_.push_back(LMBlock2e{L, 0, start, sz, pidx});
        if (sz > max_block_size_) max_block_size_ = sz;
      }
      continue;
    }

    // ELLIP_XY: exact z-reflection parity l1 + l2 + M == even (includes unnatural parity when M != 0!)
    const int Mlim = std::min(L, Mmax_eff_);
    for (int mpar = 0; mpar <= 1; ++mpar) {
      // Collect valid (l1, l2) pairs with (l1 + l2) % 2 == mpar
      std::vector<std::pair<int, int>> pairs;
      for (int l1 = 0; l1 <= cfg_.lmax; ++l1) {
        for (int l2 = 0; l2 <= cfg_.lmax; ++l2) {
          if (L < std::abs(l1 - l2) || L > l1 + l2) continue;
          if (((l1 + l2) & 1) != mpar) continue;
          pairs.emplace_back(l1, l2);
        }
      }
      if (pairs.empty()) continue;

      bool has_any_M = false;
      for (int M = -Mlim; M <= Mlim; ++M) {
        if ((std::abs(M) & 1) == mpar) {
          has_any_M = true;
          break;
        }
      }
      if (!has_any_M) continue;

      const std::size_t pidx = proto_wk_.size();
      proto_wk_.emplace_back();

      for (int M = -Mlim; M <= Mlim; ++M) {
        if ((std::abs(M) & 1) != mpar) continue;
        const std::size_t start = channels_.size();
        for (const auto& pr : pairs) {
          channels_.push_back(Channel2eEllip{pr.first, pr.second, L, M});
        }
        const std::size_t sz = pairs.size();
        lm_blocks_.push_back(LMBlock2e{L, M, start, sz, pidx});
        if (sz > max_block_size_) max_block_size_ = sz;
      }
    }
  }

  if (channels_.empty()) {
    throw std::runtime_error("No valid two-electron 6D angular channels generated");
  }

  // Exact electron exchange map: P_12 |l1 l2 L M> = (-1)^(l1+l2-L) |l2 l1 L M>
  // Singlet (S=0): symmetric spatial (+1); Triplet (S=1): antisymmetric (-1).
  const std::size_t n_chan = channels_.size();
  swap_idx_.resize(n_chan);
  swap_sign_.resize(n_chan);
  for (std::size_t b = 0; b < lm_blocks_.size(); ++b) {
    const std::size_t off = lm_blocks_[b].offset;
    const std::size_t sz = lm_blocks_[b].size;
    for (std::size_t p = 0; p < sz; ++p) {
      const std::size_t a = off + p;
      const auto& ca = channels_[a];
      int found = -1;
      for (std::size_t q = 0; q < sz; ++q) {
        const auto& cb = channels_[off + q];
        if (cb.l1 == ca.l2 && cb.l2 == ca.l1) {
          found = static_cast<int>(off + q);
          break;
        }
      }
      if (found < 0) {
        throw std::runtime_error("Incomplete exchange pair in 6D channel basis");
      }
      swap_idx_[a] = found;
      swap_sign_[a] = (((ca.l1 + ca.l2 - ca.L + cfg_.S) & 1) != 0) ? -1.0 : 1.0;
    }
  }
}

void Qprop2eEllipSolver::precompute_multipole_and_dipole() {
  const std::size_t n_chan = channels_.size();

  // 1. Precompute M-independent multipole matrices W^(k) ONCE per prototype (L, M_parity)!
  std::vector<bool> proto_done(proto_wk_.size(), false);
  for (std::size_t b = 0; b < lm_blocks_.size(); ++b) {
    const std::size_t pidx = lm_blocks_[b].proto_idx;
    if (proto_done[pidx]) continue;
    proto_done[pidx] = true;

    const std::size_t off = lm_blocks_[b].offset;
    const std::size_t nB = lm_blocks_[b].size;
    const int L = lm_blocks_[b].L;
    const int M_rep = lm_blocks_[b].M; // V_ee is an SO(3) scalar: identical for all M in [-L, L]!

    auto& bwk = proto_wk_[pidx];
    bwk.assign(static_cast<std::size_t>(Kmax_ + 1) * nB * nB, 0.0);

    for (std::size_t p = 0; p < nB; ++p) {
      const int l1 = channels_[off + p].l1;
      const int l2 = channels_[off + p].l2;
      for (std::size_t q = p; q < nB; ++q) {
        const int l1p = channels_[off + q].l1;
        const int l2p = channels_[off + q].l2;
        for (int k = 0; k <= Kmax_; ++k) {
          if (k < std::abs(l1 - l1p) || k > l1 + l1p) continue;
          if (k < std::abs(l2 - l2p) || k > l2 + l2p) continue;
          if (((l1 + l1p + k) & 1) != 0 || ((l2 + l2p + k) & 1) != 0) continue;

          double val = 0.0;
          for (int m1 = -l1; m1 <= l1; ++m1) {
            const int m2 = M_rep - m1;
            if (std::abs(m2) > l2) continue;
            const double cg_a = clebsch_gordan(l1, m1, l2, m2, L, M_rep);
            if (cg_a == 0.0) continue;
            for (int m1p = -l1p; m1p <= l1p; ++m1p) {
              const int m2p = M_rep - m1p;
              if (std::abs(m2p) > l2p) continue;
              const int qm = m1p - m1;
              if (std::abs(qm) > k) continue;
              const double cg_b = clebsch_gordan(l1p, m1p, l2p, m2p, L, M_rep);
              if (cg_b == 0.0) continue;
              const double ck1 = multipole_ck(k, l1p, m1p, l1, m1);
              const double ck2 = multipole_ck(k, l2, m2, l2p, m2p);
              val += cg_a * cg_b * ck1 * ck2;
            }
          }
          const double scaled = cfg_.vee_scale * val;
          double* dst = &bwk[static_cast<std::size_t>(k) * nB * nB];
          dst[p * nB + q] = scaled;
          dst[q * nB + p] = scaled;
        }
      }
    }
  }

  // 2. Build merged sparse CSR for exact length-gauge dipole operator & fast observable CSR
  dip_row_ptr_.assign(n_chan + 1, 0);
  dip_col_idx_.clear();
  dip_q_type_.clear();
  dip_d1_val_.clear();
  dip_d2_val_.clear();
  dip_col_idx_.reserve(n_chan * 12);
  dip_q_type_.reserve(n_chan * 12);
  dip_d1_val_.reserve(n_chan * 12);
  dip_d2_val_.reserve(n_chan * 12);

  obs_row_ptr_.assign(n_chan + 1, 0);
  obs_col_idx_.clear();
  obs_d1_val_.clear();
  obs_d2_val_.clear();
  obs_col_idx_.reserve(n_chan * 6);
  obs_d1_val_.reserve(n_chan * 6);
  obs_d2_val_.reserve(n_chan * 6);

  if (cfg_.pol_mode == PolMode2e::LINEAR_Z) {
    // Linear z-polarization: C^(1)_0 = cos(theta), delta_M = 0
    for (std::size_t a = 0; a < n_chan; ++a) {
      const int l1 = channels_[a].l1;
      const int l2 = channels_[a].l2;
      const int L = channels_[a].L;
      for (std::size_t b = 0; b < n_chan; ++b) {
        const int l1p = channels_[b].l1;
        const int l2p = channels_[b].l2;
        const int Lp = channels_[b].L;
        if (std::abs(L - Lp) > 1) continue;

        double d1 = 0.0, d2 = 0.0;
        if (l2 == l2p && std::abs(l1 - l1p) == 1) {
          for (int m1 = -l1; m1 <= l1; ++m1) {
            const int m2 = -m1;
            if (std::abs(m1) > l1p || std::abs(m2) > l2) continue;
            d1 += clebsch_gordan(l1, m1, l2, m2, L, 0) *
                  clebsch_gordan(l1p, m1, l2p, m2, Lp, 0) *
                  multipole_ck(1, l1, m1, l1p, m1);
          }
        }
        if (l1 == l1p && std::abs(l2 - l2p) == 1) {
          for (int m2 = -l2; m2 <= l2; ++m2) {
            const int m1 = -m2;
            if (std::abs(m2) > l2p || std::abs(m1) > l1) continue;
            d2 += clebsch_gordan(l1, m1, l2, m2, L, 0) *
                  clebsch_gordan(l1p, m1, l2p, m2, Lp, 0) *
                  multipole_ck(1, l2, m2, l2p, m2);
          }
        }
        if (std::abs(d1) > 1e-16 || std::abs(d2) > 1e-16) {
          dip_col_idx_.push_back(b);
          dip_q_type_.push_back(0);
          dip_d1_val_.push_back(d1);
          dip_d2_val_.push_back(d2);
          if (b > a) {
            obs_col_idx_.push_back(b);
            obs_d1_val_.push_back(d1);
            obs_d2_val_.push_back(d2);
          }
        }
      }
      dip_row_ptr_[a + 1] = dip_col_idx_.size();
      obs_row_ptr_[a + 1] = obs_col_idx_.size();
    }
    return;
  }

  // ELLIP_XY:
  //   x/r = (C^(1)_{-1} - C^(1)_{+1})/sqrt(2), y/r = i*(C^(1)_{-1} + C^(1)_{+1})/sqrt(2)
  //   H_dip = E_+ * [r1 D1_- + r2 D2_-] + E_+^* * [r1 D1_-^T + r2 D2_-^T]
  //   where E_+ = (Ex + i Ey)/sqrt(2), and D_- has Ma = Mb - 1 (<a| C^(1)_{-1} |b>).
  //   For Ma = Mb + 1: <a| -C^(1)_{+1} |b> = <b| C^(1)_{-1} |a> = D_-(b, a)!
  for (std::size_t a = 0; a < n_chan; ++a) {
    const int l1 = channels_[a].l1;
    const int l2 = channels_[a].l2;
    const int L = channels_[a].L;
    const int Ma = channels_[a].M;

    for (std::size_t b = 0; b < n_chan; ++b) {
      const int l1p = channels_[b].l1;
      const int l2p = channels_[b].l2;
      const int Lp = channels_[b].L;
      const int Mb = channels_[b].M;
      const int dM = Mb - Ma; // +1 => Ma = Mb - 1 (q_type=+1, C_{-1}); -1 => Ma = Mb + 1 (q_type=-1)
      if (std::abs(dM) != 1 || std::abs(L - Lp) > 1) continue;

      double d1 = 0.0, d2 = 0.0;
      if (dM == +1) {
        // Compute <a | C^(1)_{-1}(j) | b> directly (m_a - m_b = -1 => m_b = m_a + 1)
        if (l2 == l2p && std::abs(l1 - l1p) == 1) {
          for (int m1 = -l1; m1 <= l1; ++m1) {
            const int m2 = Ma - m1;
            const int m1p = m1 + 1;
            if (std::abs(m2) > l2 || std::abs(m1p) > l1p) continue;
            d1 += clebsch_gordan(l1, m1, l2, m2, L, Ma) *
                  clebsch_gordan(l1p, m1p, l2p, m2, Lp, Mb) *
                  multipole_ck(1, l1, m1, l1p, m1p);
          }
        }
        if (l1 == l1p && std::abs(l2 - l2p) == 1) {
          for (int m2 = -l2; m2 <= l2; ++m2) {
            const int m1 = Ma - m2;
            const int m2p = m2 + 1;
            if (std::abs(m1) > l1 || std::abs(m2p) > l2p) continue;
            d2 += clebsch_gordan(l1, m1, l2, m2, L, Ma) *
                  clebsch_gordan(l1p, m1, l2p, m2p, Lp, Mb) *
                  multipole_ck(1, l2, m2, l2p, m2p);
          }
        }
      } else {
        // dM == -1 (Ma = Mb + 1): <a | -C^(1)_{+1}(j) | b> = <b | C^(1)_{-1}(j) | a>
        if (l2 == l2p && std::abs(l1 - l1p) == 1) {
          for (int m1p = -l1p; m1p <= l1p; ++m1p) {
            const int m2 = Mb - m1p;
            const int m1 = m1p + 1;
            if (std::abs(m2) > l2 || std::abs(m1) > l1) continue;
            d1 += clebsch_gordan(l1p, m1p, l2p, m2, Lp, Mb) *
                  clebsch_gordan(l1, m1, l2, m2, L, Ma) *
                  multipole_ck(1, l1p, m1p, l1, m1);
          }
        }
        if (l1 == l1p && std::abs(l2 - l2p) == 1) {
          for (int m2p = -l2p; m2p <= l2p; ++m2p) {
            const int m1 = Mb - m2p;
            const int m2 = m2p + 1;
            if (std::abs(m1) > l1 || std::abs(m2) > l2) continue;
            d2 += clebsch_gordan(l1p, m1, l2p, m2p, Lp, Mb) *
                  clebsch_gordan(l1, m1, l2, m2, L, Ma) *
                  multipole_ck(1, l2p, m2p, l2, m2);
          }
        }
      }

      if (std::abs(d1) > 1e-16 || std::abs(d2) > 1e-16) {
        dip_col_idx_.push_back(b);
        dip_q_type_.push_back(static_cast<std::int8_t>(dM));
        dip_d1_val_.push_back(d1);
        dip_d2_val_.push_back(d2);
        if (dM == +1) {
          obs_col_idx_.push_back(b);
          obs_d1_val_.push_back(d1);
          obs_d2_val_.push_back(d2);
        }
      }
    }
    dip_row_ptr_[a + 1] = dip_col_idx_.size();
    obs_row_ptr_[a + 1] = obs_col_idx_.size();
  }
}

void Qprop2eEllipSolver::precompute_velocity_gauge_blocks() {
  const std::size_t n_chan = channels_.size();
  const std::size_t nnz = dip_col_idx_.size();
  ang_g1_val_.assign(nnz, 0.0);
  ang_g2_val_.assign(nnz, 0.0);
  ang_g1_max_ = 0.0;
  ang_g2_max_ = 0.0;

  const double pref = (cfg_.pol_mode == PolMode2e::LINEAR_Z) ? 1.0 : 0.70710678118654752440;
  for (std::size_t a = 0; a < n_chan; ++a) {
    const int l1a = channels_[a].l1;
    const int l2a = channels_[a].l2;
    double r1_sum = 0.0, r2_sum = 0.0;
    for (std::size_t p = dip_row_ptr_[a]; p < dip_row_ptr_[a + 1]; ++p) {
      const std::size_t b = dip_col_idx_[p];
      const int l1b = channels_[b].l1;
      const int l2b = channels_[b].l2;
      const double dl1 = 0.5 * static_cast<double>(l1b * (l1b + 1) - l1a * (l1a + 1));
      const double dl2 = 0.5 * static_cast<double>(l2b * (l2b + 1) - l2a * (l2a + 1));
      ang_g1_val_[p] = dl1 * dip_d1_val_[p];
      ang_g2_val_[p] = dl2 * dip_d2_val_[p];
      r1_sum += std::abs(ang_g1_val_[p]) * pref;
      r2_sum += std::abs(ang_g2_val_[p]) * pref;
    }
    if (r1_sum > ang_g1_max_) ang_g1_max_ = r1_sum;
    if (r2_sum > ang_g2_max_) ang_g2_max_ = r2_sum;
  }

  // Group channels by fixed l1 (strictly conserved by electron-2 operator X2 / Z2)
  // and diagonalize real symmetric X2 (or Z2) ONCE at construction!
  mix_blocks_.clear();
  max_mix_block_ = 1;
  std::vector<int> chan_to_local(n_chan, -1);

  for (int l1 = 0; l1 <= cfg_.lmax; ++l1) {
    L1MixBlock2e blk;
    blk.l_fixed = l1;
    for (std::size_t a = 0; a < n_chan; ++a) {
      if (channels_[a].l1 == l1) {
        chan_to_local[a] = static_cast<int>(blk.chan_idx.size());
        blk.chan_idx.push_back(a);
        blk.chan_M.push_back(channels_[a].M);
      } else {
        chan_to_local[a] = -1;
      }
    }
    const std::size_t sz = blk.chan_idx.size();
    if (sz == 0) continue;

    std::vector<double> X2(sz * sz, 0.0);
    for (std::size_t p = 0; p < sz; ++p) {
      const std::size_t a = blk.chan_idx[p];
      for (std::size_t k = dip_row_ptr_[a]; k < dip_row_ptr_[a + 1]; ++k) {
        const double d2 = dip_d2_val_[k];
        if (d2 == 0.0) continue;
        const int q = chan_to_local[dip_col_idx_[k]];
        if (q >= 0) {
          X2[p * sz + static_cast<std::size_t>(q)] = pref * d2;
        }
      }
    }
    jacobi_symmetric_eigen(static_cast<int>(sz), X2, blk.evals, blk.Q, 120);
    // Two-pass Modified Gram-Schmidt polish on Q columns for machine-precision unitarity
    // across tens of thousands of time steps (zero runtime cost: done once at startup).
    for (int pass = 0; pass < 2; ++pass) {
      for (std::size_t k = 0; k < sz; ++k) {
        for (std::size_t j = 0; j < k; ++j) {
          double dot = 0.0;
          for (std::size_t p = 0; p < sz; ++p) dot += blk.Q[p * sz + j] * blk.Q[p * sz + k];
          for (std::size_t p = 0; p < sz; ++p) blk.Q[p * sz + k] -= dot * blk.Q[p * sz + j];
        }
        double nrm = 0.0;
        for (std::size_t p = 0; p < sz; ++p) nrm += blk.Q[p * sz + k] * blk.Q[p * sz + k];
        if (nrm > 0.0) {
          const double inv = 1.0 / std::sqrt(nrm);
          for (std::size_t p = 0; p < sz; ++p) blk.Q[p * sz + k] *= inv;
        }
      }
    }
    if (sz > max_mix_block_) max_mix_block_ = sz;
    mix_blocks_.push_back(std::move(blk));
  }
}

void Qprop2eEllipSolver::eval_block_vee_matrix(std::size_t blk_idx, std::size_t i1,
                                               std::size_t i2, double* out_V) const {
  const std::size_t nB = lm_blocks_[blk_idx].size;
  const std::size_t nB2 = nB * nB;
  const std::size_t ilo = (i1 <= i2) ? i1 : i2;
  const std::size_t ihi = (i1 <= i2) ? i2 : i1;
  const double u = static_cast<double>(ilo + 1) / static_cast<double>(ihi + 1);
  const double inv_rhi = 1.0 / (static_cast<double>(ihi + 1) * cfg_.dr);
  const double* bwk = proto_wk_[lm_blocks_[blk_idx].proto_idx].data();

  const double* wk_top = &bwk[static_cast<std::size_t>(Kmax_) * nB2];
  for (std::size_t m = 0; m < nB2; ++m) out_V[m] = wk_top[m];
  for (int k = Kmax_ - 1; k >= 0; --k) {
    const double* wk = &bwk[static_cast<std::size_t>(k) * nB2];
    for (std::size_t m = 0; m < nB2; ++m) out_V[m] = out_V[m] * u + wk[m];
  }
  for (std::size_t m = 0; m < nB2; ++m) out_V[m] *= inv_rhi;
}

std::size_t Qprop2eEllipSolver::vee_aux_bytes() const {
  std::size_t bytes = 0;
  for (const auto& bwk : proto_wk_) bytes += bwk.size() * sizeof(double);
  return bytes;
}

std::size_t Qprop2eEllipSolver::local_wavefunc_bytes() const {
  return (phi_.size() + phi_T_.size() + phi0_.size() + mpi_scratch_.size()) * sizeof(cplx);
}

// ============================================================================
// Distributed Slab Transpose & Wavefunction Symmetries
// ============================================================================

void Qprop2eEllipSolver::transpose_slab(const std::vector<cplx>& src,
                                        std::vector<cplx>& dst) const {
  const std::size_t Nr = cfg_.Nr;
  const std::size_t n_chan = channels_.size();
  const int nthreads = std::max(1, cfg_.num_threads);

  if (comm_.size <= 1) {
    const std::size_t stride = Nr * Nr;
#ifdef _OPENMP
#pragma omp parallel for num_threads(nthreads) collapse(2) schedule(static) if (nthreads > 1)
#endif
    for (std::size_t a = 0; a < n_chan; ++a) {
      for (std::size_t i1 = 0; i1 < Nr; ++i1) {
        const cplx* s = &src[a * stride + i1 * Nr];
        cplx* d_base = &dst[a * stride + i1];
        for (std::size_t i2 = 0; i2 < Nr; ++i2) {
          d_base[i2 * Nr] = s[i2];
        }
      }
    }
    return;
  }

  const std::size_t P = static_cast<std::size_t>(comm_.size);
  const std::size_t Lr = local_Nr_;
  const std::size_t loc_stride = Lr * Nr;

  std::vector<std::size_t> counts(P), displs(P);
  std::size_t running = 0;
  for (std::size_t r = 0; r < P; ++r) {
    counts[r] = n_chan * Lr * rank_local_Nr_[r];
    displs[r] = running;
    running += counts[r];
  }

  if (Lr > 0) {
#ifdef _OPENMP
#pragma omp parallel for num_threads(nthreads) collapse(2) schedule(static) if (nthreads > 1)
#endif
    for (std::size_t d = 0; d < P; ++d) {
      for (std::size_t a = 0; a < n_chan; ++a) {
        const std::size_t Ld = rank_local_Nr_[d];
        if (Ld == 0) continue;
        const std::size_t col0 = rank_i1_start_[d];
        cplx* out_p = &mpi_scratch_[displs[d] + a * Lr * Ld];
        const cplx* in_base = &src[a * loc_stride];
        for (std::size_t u = 0; u < Lr; ++u) {
          const cplx* row = &in_base[u * Nr + col0];
          std::copy(row, row + Ld, &out_p[u * Ld]);
        }
      }
    }
  }

  comm_.alltoallv_cplx(mpi_scratch_.data(), counts.data(), displs.data(),
                       dst.data(), counts.data(), displs.data());

  if (Lr > 0) {
    std::copy(dst.begin(), dst.end(), mpi_scratch_.begin());
#ifdef _OPENMP
#pragma omp parallel for num_threads(nthreads) collapse(2) schedule(static) if (nthreads > 1)
#endif
    for (std::size_t s = 0; s < P; ++s) {
      for (std::size_t a = 0; a < n_chan; ++a) {
        const std::size_t Ls = rank_local_Nr_[s];
        if (Ls == 0) continue;
        const std::size_t row0 = rank_i1_start_[s];
        const cplx* in_p = &mpi_scratch_[displs[s] + a * Ls * Lr];
        cplx* out_base = &dst[a * loc_stride];
        for (std::size_t u = 0; u < Ls; ++u) {
          const cplx* block = &in_p[u * Lr];
          for (std::size_t v = 0; v < Lr; ++v) {
            out_base[v * Nr + row0 + u] = block[v];
          }
        }
      }
    }
  }
}

void Qprop2eEllipSolver::init_helium_trial(double Z_eff) {
  std::fill(phi_.begin(), phi_.end(), cplx(0.0, 0.0));
  const std::size_t Nr = cfg_.Nr;
  const std::size_t stride = local_Nr_ * Nr;

  if (cfg_.S == 0) {
    // Ground state (l1=0, l2=0, L=0, M=0) is always channel 0
    for (std::size_t u1 = 0; u1 < local_Nr_; ++u1) {
      const double r1 = static_cast<double>(i1_start_ + u1 + 1) * cfg_.dr;
      const double f1 = r1 * std::exp(-Z_eff * r1);
      for (std::size_t i2 = 0; i2 < Nr; ++i2) {
        const double r2 = static_cast<double>(i2 + 1) * cfg_.dr;
        phi_[u1 * Nr + i2] = cplx(f1 * r2 * std::exp(-Z_eff * r2), 0.0);
      }
    }
  } else {
    // 1s2s triplet antisymmetric radial state in channel 0
    const double z1 = cfg_.Z;
    const double z2 = 0.5 * std::max(0.5, cfg_.Z - 1.0);
    for (std::size_t u1 = 0; u1 < local_Nr_; ++u1) {
      const double r1 = static_cast<double>(i1_start_ + u1 + 1) * cfg_.dr;
      const double a1 = r1 * std::exp(-z1 * r1);
      const double b1 = r1 * (1.0 - 0.5 * z2 * r1) * std::exp(-z2 * r1);
      for (std::size_t i2 = 0; i2 < Nr; ++i2) {
        const double r2 = static_cast<double>(i2 + 1) * cfg_.dr;
        const double a2 = r2 * std::exp(-z1 * r2);
        const double b2 = r2 * (1.0 - 0.5 * z2 * r2) * std::exp(-z2 * r2);
        phi_[0 * stride + u1 * Nr + i2] = cplx(a1 * b2 - b1 * a2, 0.0);
      }
    }
  }
  symmetrize();
  normalize();
}

double Qprop2eEllipSolver::norm() const {
  double s = 0.0;
  const std::size_t n = phi_.size();
  const int nthreads = std::max(1, cfg_.num_threads);
#ifdef _OPENMP
#pragma omp parallel for num_threads(nthreads) reduction(+ : s) schedule(static) if (nthreads > 1 && n > 4096)
#endif
  for (std::size_t k = 0; k < n; ++k) s += std::norm(phi_[k]);
  comm_.allreduce_sum(&s, 1);
  return s * cfg_.dr * cfg_.dr;
}

double Qprop2eEllipSolver::normalize() {
  const double nrm = norm();
  if (nrm > 0.0) {
    const double inv = 1.0 / std::sqrt(nrm);
    const std::size_t n = phi_.size();
    const int nthreads = std::max(1, cfg_.num_threads);
#ifdef _OPENMP
#pragma omp parallel for num_threads(nthreads) schedule(static) if (nthreads > 1 && n > 4096)
#endif
    for (std::size_t k = 0; k < n; ++k) phi_[k] *= inv;
  }
  return nrm;
}

void Qprop2eEllipSolver::symmetrize() {
  transpose_slab(phi_, phi_T_);
  const std::size_t n_chan = channels_.size();
  const std::size_t stride = local_Nr_ * cfg_.Nr;
  if (stride == 0) return;
  const int nthreads = std::max(1, cfg_.num_threads);
#ifdef _OPENMP
#pragma omp parallel for num_threads(nthreads) schedule(static) if (nthreads > 1)
#endif
  for (std::size_t a = 0; a < n_chan; ++a) {
    const std::size_t b = static_cast<std::size_t>(swap_idx_[a]);
    const double sgn = swap_sign_[a];
    cplx* pa = &phi_[a * stride];
    const cplx* ptb = &phi_T_[b * stride];
    for (std::size_t k = 0; k < stride; ++k) {
      pa[k] = 0.5 * (pa[k] + sgn * ptb[k]);
    }
  }
}

double Qprop2eEllipSolver::exchange_symmetry_residual() const {
  transpose_slab(phi_, phi_T_);
  const std::size_t n_chan = channels_.size();
  const std::size_t stride = local_Nr_ * cfg_.Nr;
  double max_err = 0.0;
  for (std::size_t a = 0; a < n_chan; ++a) {
    const std::size_t b = static_cast<std::size_t>(swap_idx_[a]);
    const double sgn = swap_sign_[a];
    const cplx* pa = &phi_[a * stride];
    const cplx* ptb = &phi_T_[b * stride];
    for (std::size_t k = 0; k < stride; ++k) {
      const double e = std::abs(pa[k] - sgn * ptb[k]);
      if (e > max_err) max_err = e;
    }
  }
  comm_.allreduce_max(&max_err, 1);
  return max_err;
}

// ============================================================================
// Prototype-Grouped M-Shared Low-Memory V_ee Propagator
// ============================================================================

LINESHINE_NO_SLP
void Qprop2eEllipSolver::apply_vee_half(bool imag_time, double dt_half) {
  const std::size_t Nr = cfg_.Nr;
  const std::size_t n_pts = local_Nr_ * Nr;
  if (dt_half == 0.0 || n_pts == 0 || cfg_.vee_scale == 0.0) return;

  const std::size_t stride = n_pts;
  const int nthreads = std::max(1, cfg_.num_threads);
  const std::size_t n_blks = lm_blocks_.size();

#ifdef _OPENMP
#pragma omp parallel num_threads(nthreads) if (nthreads > 1)
#endif
  {
#ifdef _OPENMP
    const int tid = (nthreads > 1) ? omp_get_thread_num() : 0;
#else
    const int tid = 0;
#endif
    auto& vs = vee_pool_[static_cast<std::size_t>(tid)];
    double* H = vs.H.data();
    double* Htilde = vs.Htilde.data();
    double* evals = vs.evals.data();
    double* Q = vs.Q.data();

#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
    for (std::size_t idx = 0; idx < n_pts; ++idx) {
      const std::size_t i1 = i1_start_ + idx / Nr;
      const std::size_t i2 = idx % Nr;

      // Group contiguous blocks sharing the same (L, M_parity) prototype so H / Htilde / Jacobi
      // is built ONLY ONCE across all M in [-L, +L] -> 3x-5x faster V_ee in 6D!
      std::size_t b0 = 0;
      while (b0 < n_blks) {
        const std::size_t pidx = lm_blocks_[b0].proto_idx;
        const std::size_t nB = lm_blocks_[b0].size;
        std::size_t b1 = b0 + 1;
        while (b1 < n_blks && lm_blocks_[b1].proto_idx == pidx) ++b1;

        // Quick check if ANY M-block in [b0, b1) is non-zero at this (i1, i2)
        bool any_active = false;
        for (std::size_t b = b0; b < b1 && !any_active; ++b) {
          const std::size_t off = lm_blocks_[b].offset;
          for (std::size_t p = 0; p < nB; ++p) {
            const cplx z = phi_[(off + p) * stride + idx];
            if (z.real() != 0.0 || z.imag() != 0.0) {
              any_active = true;
              break;
            }
          }
        }
        if (!any_active) {
          b0 = b1;
          continue;
        }

        if (nB == 1) {
          double v00 = 0.0;
          eval_block_vee_matrix(b0, i1, i2, &v00);
          const double theta = -dt_half * v00;
          const cplx fac = imag_time ? cplx(std::exp(theta), 0.0)
                                     : cplx(std::cos(theta), std::sin(theta));
          for (std::size_t b = b0; b < b1; ++b) {
            const std::size_t off = lm_blocks_[b].offset;
            const cplx z = phi_[off * stride + idx];
            phi_[off * stride + idx] = cplx(fac.real() * z.real() - fac.imag() * z.imag(),
                                            fac.real() * z.imag() + fac.imag() * z.real());
          }
          b0 = b1;
          continue;
        }

        eval_block_vee_matrix(b0, i1, i2, H);
        const std::size_t nB2 = nB * nB;
        for (std::size_t m = 0; m < nB2; ++m) H[m] *= dt_half;

        double a_min = 1e300;
        double b_max = -1e300;
        for (std::size_t p = 0; p < nB; ++p) {
          double rad = 0.0;
          const double* row = &H[p * nB];
          for (std::size_t q = 0; q < nB; ++q) {
            if (q != p) rad += std::abs(row[q]);
          }
          const double hpp = row[p];
          if (hpp - rad < a_min) a_min = hpp - rad;
          if (hpp + rad > b_max) b_max = hpp + rad;
        }
        const double c_mid = 0.5 * (a_min + b_max);
        const double R_half = 0.5 * (b_max - a_min);

        if (R_half <= 1e-16) {
          const cplx fac = imag_time ? cplx(std::exp(-c_mid), 0.0)
                                     : cplx(std::cos(-c_mid), std::sin(-c_mid));
          for (std::size_t b = b0; b < b1; ++b) {
            const std::size_t off = lm_blocks_[b].offset;
            for (std::size_t p = 0; p < nB; ++p) {
              const cplx z = phi_[(off + p) * stride + idx];
              phi_[(off + p) * stride + idx] =
                  cplx(fac.real() * z.real() - fac.imag() * z.imag(),
                       fac.real() * z.imag() + fac.imag() * z.real());
            }
          }
        } else if (R_half <= 1.0) {
          const double inv_R = 1.0 / R_half;
          for (std::size_t p = 0; p < nB; ++p) {
            for (std::size_t q = 0; q < nB; ++q) {
              Htilde[p * nB + q] = (H[p * nB + q] - (p == q ? c_mid : 0.0)) * inv_R;
            }
          }
          // Precompute Bessel coefficients once for all M-blocks in [b0, b1)
          double bcoeff[26];
          int max_m = 1;
          if (!imag_time) {
            bcoeff[0] = bessel_j_unit(0, R_half);
            bcoeff[1] = 2.0 * bessel_j_unit(1, R_half);
            for (int m = 2; m <= 24; ++m) {
              const double jm = 2.0 * bessel_j_unit(m, R_half);
              if (jm < 2.5e-16) break;
              bcoeff[m] = jm;
              max_m = m;
            }
          } else {
            bcoeff[0] = bessel_i_unit(0, R_half);
            bcoeff[1] = -2.0 * bessel_i_unit(1, R_half);
            for (int m = 2; m <= 24; ++m) {
              const double imv = 2.0 * bessel_i_unit(m, R_half);
              if (imv < 2.5e-16 * bcoeff[0]) break;
              bcoeff[m] = (m & 1) ? -imv : imv;
              max_m = m;
            }
          }
          const cplx pref = imag_time ? cplx(std::exp(-c_mid), 0.0)
                                      : cplx(std::cos(-c_mid), std::sin(-c_mid));

          for (std::size_t b = b0; b < b1; ++b) {
            const std::size_t off = lm_blocks_[b].offset;
            cplx* t_prev = vs.t_prev.data();
            cplx* t_curr = vs.t_curr.data();
            cplx* t_next = vs.t_next.data();
            cplx* acc = vs.acc.data();

            bool nz = false;
            for (std::size_t p = 0; p < nB; ++p) {
              const cplx z = phi_[(off + p) * stride + idx];
              t_prev[p] = z;
              if (z.real() != 0.0 || z.imag() != 0.0) nz = true;
            }
            if (!nz) continue;

            for (std::size_t p = 0; p < nB; ++p) {
              double sr = 0.0, si = 0.0;
              const double* row = &Htilde[p * nB];
              for (std::size_t q = 0; q < nB; ++q) {
                sr += row[q] * t_prev[q].real();
                si += row[q] * t_prev[q].imag();
              }
              t_curr[p] = cplx(sr, si);
            }

            if (!imag_time) {
              for (std::size_t p = 0; p < nB; ++p) {
                acc[p] = cplx(bcoeff[0] * t_prev[p].real() + bcoeff[1] * t_curr[p].imag(),
                              bcoeff[0] * t_prev[p].imag() - bcoeff[1] * t_curr[p].real());
              }
              for (int m = 2; m <= max_m; ++m) {
                const double jm = bcoeff[m];
                for (std::size_t p = 0; p < nB; ++p) {
                  double sr = 0.0, si = 0.0;
                  const double* row = &Htilde[p * nB];
                  for (std::size_t q = 0; q < nB; ++q) {
                    sr += row[q] * t_curr[q].real();
                    si += row[q] * t_curr[q].imag();
                  }
                  const double tnr = 2.0 * sr - t_prev[p].real();
                  const double tni = 2.0 * si - t_prev[p].imag();
                  t_next[p] = cplx(tnr, tni);
                  switch (m & 3) {
                    case 0: acc[p] = cplx(acc[p].real() + jm * tnr, acc[p].imag() + jm * tni); break;
                    case 1: acc[p] = cplx(acc[p].real() + jm * tni, acc[p].imag() - jm * tnr); break;
                    case 2: acc[p] = cplx(acc[p].real() - jm * tnr, acc[p].imag() - jm * tni); break;
                    default: acc[p] = cplx(acc[p].real() - jm * tni, acc[p].imag() + jm * tnr); break;
                  }
                }
                std::swap(t_prev, t_curr);
                std::swap(t_curr, t_next);
              }
            } else {
              for (std::size_t p = 0; p < nB; ++p) {
                acc[p] = cplx(bcoeff[0] * t_prev[p].real() + bcoeff[1] * t_curr[p].real(),
                              bcoeff[0] * t_prev[p].imag() + bcoeff[1] * t_curr[p].imag());
              }
              for (int m = 2; m <= max_m; ++m) {
                const double cim = bcoeff[m];
                for (std::size_t p = 0; p < nB; ++p) {
                  double sr = 0.0, si = 0.0;
                  const double* row = &Htilde[p * nB];
                  for (std::size_t q = 0; q < nB; ++q) {
                    sr += row[q] * t_curr[q].real();
                    si += row[q] * t_curr[q].imag();
                  }
                  const double tnr = 2.0 * sr - t_prev[p].real();
                  const double tni = 2.0 * si - t_prev[p].imag();
                  t_next[p] = cplx(tnr, tni);
                  acc[p] = cplx(acc[p].real() + cim * tnr, acc[p].imag() + cim * tni);
                }
                std::swap(t_prev, t_curr);
                std::swap(t_curr, t_next);
              }
            }

            for (std::size_t p = 0; p < nB; ++p) {
              phi_[(off + p) * stride + idx] =
                  cplx(pref.real() * acc[p].real() - pref.imag() * acc[p].imag(),
                       pref.real() * acc[p].imag() + pref.imag() * acc[p].real());
            }
          }
        } else {
          // Stiff near-origin corner (R_half > 1): ONE Jacobi eigendecomposition shared by all M!
          jacobi_symmetric_eigen_raw(static_cast<int>(nB), H, evals, Q);
          cplx* exp_fac = vs.acc.data();
          for (std::size_t c = 0; c < nB; ++c) {
            exp_fac[c] = imag_time ? cplx(std::exp(-evals[c]), 0.0)
                                   : cplx(std::cos(-evals[c]), std::sin(-evals[c]));
          }
          cplx* v_loc = vs.t_prev.data();
          cplx* v_rot = vs.t_curr.data();
          for (std::size_t b = b0; b < b1; ++b) {
            const std::size_t off = lm_blocks_[b].offset;
            bool nz = false;
            for (std::size_t p = 0; p < nB; ++p) {
              const cplx z = phi_[(off + p) * stride + idx];
              v_loc[p] = z;
              if (z.real() != 0.0 || z.imag() != 0.0) nz = true;
            }
            if (!nz) continue;

            for (std::size_t c = 0; c < nB; ++c) {
              double sr = 0.0, si = 0.0;
              for (std::size_t p = 0; p < nB; ++p) {
                sr += Q[p * nB + c] * v_loc[p].real();
                si += Q[p * nB + c] * v_loc[p].imag();
              }
              v_rot[c] = cplx(exp_fac[c].real() * sr - exp_fac[c].imag() * si,
                              exp_fac[c].real() * si + exp_fac[c].imag() * sr);
            }
            for (std::size_t p = 0; p < nB; ++p) {
              double sr = 0.0, si = 0.0;
              for (std::size_t c = 0; c < nB; ++c) {
                sr += Q[p * nB + c] * v_rot[c].real();
                si += Q[p * nB + c] * v_rot[c].imag();
              }
              phi_[(off + p) * stride + idx] = cplx(sr, si);
            }
          }
        }
        b0 = b1;
      }
    }
  }
}

// ============================================================================
// Exact Unitary O(N_chan) Sparse CSR Chebyshev Dipole Propagator (6D Elliptical!)
// ============================================================================

LINESHINE_NO_SLP
void Qprop2eEllipSolver::apply_dipole_half(double ex, double ey, double ez, double dt_half) {
  const std::size_t Nr = cfg_.Nr;
  const std::size_t n_pts = local_Nr_ * Nr;
  const std::size_t n_chan = channels_.size();
  if (dt_half == 0.0 || n_chan <= 1 || n_pts == 0) return;

  const bool is_lin_z = (cfg_.pol_mode == PolMode2e::LINEAR_Z);
  const double emag = is_lin_z ? std::abs(ez) : std::hypot(ex, ey);
  if (emag < 1e-18) return;

  constexpr double inv_sqrt2 = 0.70710678118654752440;
  // Unit complex field: E_+ / |E| = (Ex + i Ey) / (sqrt(2) * |E|)
  const double er = is_lin_z ? ((ez >= 0.0) ? 1.0 : -1.0) : (ex * inv_sqrt2 / emag);
  const double ei = is_lin_z ? 0.0 : (ey * inv_sqrt2 / emag);

  const double abs_coeff_dr = std::abs(dt_half) * emag * cfg_.dr;
  const double dt_sgn = (dt_half >= 0.0) ? 1.0 : -1.0;

  const std::size_t s_min = i1_start_;
  const std::size_t s_max = i1_start_ + local_Nr_ - 1 + (Nr - 1);
  if (dip_bessel_tbl_.size() <= s_max) dip_bessel_tbl_.resize(s_max + 1);
  for (std::size_t s = s_min; s <= s_max; ++s) {
    const double R_s = abs_coeff_dr * static_cast<double>(s + 2);
    bessel_j_all(R_s, dip_bessel_tbl_[s], 2.5e-16);
  }

  const std::size_t stride = n_pts;
  const int nthreads = std::max(1, cfg_.num_threads);
  const std::size_t* row_ptr = dip_row_ptr_.data();
  const std::size_t* col_idx = dip_col_idx_.data();
  const std::int8_t* q_type = dip_q_type_.data();
  const double* d1_val = dip_d1_val_.data();
  const double* d2_val = dip_d2_val_.data();

#ifdef _OPENMP
#pragma omp parallel num_threads(nthreads) if (nthreads > 1)
#endif
  {
#ifdef _OPENMP
    const int tid = (nthreads > 1) ? omp_get_thread_num() : 0;
#else
    const int tid = 0;
#endif
    cplx* base = vec_pool_[static_cast<std::size_t>(tid)].data();

#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
    for (std::size_t idx = 0; idx < n_pts; ++idx) {
      const std::size_t i1 = i1_start_ + idx / Nr;
      const std::size_t i2 = idx % Nr;
      const std::size_t s_idx = i1 + i2;
      const auto& jm_vec = dip_bessel_tbl_[s_idx];
      const std::size_t n_ord = jm_vec.size();
      if (n_ord <= 1) continue;

      cplx* t_prev = base;
      cplx* t_curr = base + n_chan;
      cplx* t_next = base + 2 * n_chan;
      cplx* acc = base + 3 * n_chan;

      bool non_zero = false;
      for (std::size_t a = 0; a < n_chan; ++a) {
        const cplx val = phi_[a * stride + idx];
        t_prev[a] = val;
        if (val.real() != 0.0 || val.imag() != 0.0) non_zero = true;
      }
      if (!non_zero) continue;

      const double inv_rsum = dt_sgn / static_cast<double>(s_idx + 2);
      const double w1 = static_cast<double>(i1 + 1) * inv_rsum;
      const double w2 = static_cast<double>(i2 + 1) * inv_rsum;

      // T_1 = Stilde * T_0
      for (std::size_t a = 0; a < n_chan; ++a) {
        double sr = 0.0, si = 0.0;
        const std::size_t p0 = row_ptr[a];
        const std::size_t p1 = row_ptr[a + 1];
        for (std::size_t p = p0; p < p1; ++p) {
          const double sc = w1 * d1_val[p] + w2 * d2_val[p];
          const cplx v = t_prev[col_idx[p]];
          const double qe = static_cast<double>(q_type[p]) * ei;
          const double fr = sc * er;
          const double fi = sc * qe;
          sr += fr * v.real() - fi * v.imag();
          si += fr * v.imag() + fi * v.real();
        }
        t_curr[a] = cplx(sr, si);
      }

      const double j0 = jm_vec[0];
      const double j1 = 2.0 * jm_vec[1];
      for (std::size_t a = 0; a < n_chan; ++a) {
        acc[a] = cplx(j0 * t_prev[a].real() + j1 * t_curr[a].imag(),
                      j0 * t_prev[a].imag() - j1 * t_curr[a].real());
      }

      for (std::size_t m = 2; m < n_ord; ++m) {
        const double jm2 = 2.0 * jm_vec[m];
        const unsigned m4 = static_cast<unsigned>(m & 3u);
        for (std::size_t a = 0; a < n_chan; ++a) {
          double sr = 0.0, si = 0.0;
          const std::size_t p0 = row_ptr[a];
          const std::size_t p1 = row_ptr[a + 1];
          for (std::size_t p = p0; p < p1; ++p) {
            const double sc = w1 * d1_val[p] + w2 * d2_val[p];
            const cplx v = t_curr[col_idx[p]];
            const double qe = static_cast<double>(q_type[p]) * ei;
            const double fr = sc * er;
            const double fi = sc * qe;
            sr += fr * v.real() - fi * v.imag();
            si += fr * v.imag() + fi * v.real();
          }
          const double tnr = 2.0 * sr - t_prev[a].real();
          const double tni = 2.0 * si - t_prev[a].imag();
          t_next[a] = cplx(tnr, tni);
          switch (m4) {
            case 0u: acc[a] = cplx(acc[a].real() + jm2 * tnr, acc[a].imag() + jm2 * tni); break;
            case 1u: acc[a] = cplx(acc[a].real() + jm2 * tni, acc[a].imag() - jm2 * tnr); break;
            case 2u: acc[a] = cplx(acc[a].real() - jm2 * tnr, acc[a].imag() - jm2 * tni); break;
            default: acc[a] = cplx(acc[a].real() - jm2 * tni, acc[a].imag() + jm2 * tnr); break;
          }
        }
        cplx* tmp = t_prev;
        t_prev = t_curr;
        t_curr = t_next;
        t_next = tmp;
      }

      for (std::size_t a = 0; a < n_chan; ++a) {
        phi_[a * stride + idx] = acc[a];
      }
    }
  }
}

// ============================================================================
// Exact 6D Velocity-Gauge Propagators: H_ang (1/r sparse Cheb) & H_mix (d/dr)
// ============================================================================

LINESHINE_NO_SLP
void Qprop2eEllipSolver::apply_vel_ang_half(double ax, double ay, double az, double dt_half) {
  const std::size_t Nr = cfg_.Nr;
  const std::size_t n_pts = local_Nr_ * Nr;
  const std::size_t n_chan = channels_.size();
  if (dt_half == 0.0 || n_chan <= 1 || n_pts == 0) return;

  const bool is_lin_z = (cfg_.pol_mode == PolMode2e::LINEAR_Z);
  const double amag = is_lin_z ? std::abs(az) : std::hypot(ax, ay);
  if (amag < 1e-18 || (ang_g1_max_ == 0.0 && ang_g2_max_ == 0.0)) return;

  constexpr double inv_sqrt2 = 0.70710678118654752440;
  const double ar_unit = is_lin_z ? ((az >= 0.0) ? 1.0 : -1.0) : (ax * inv_sqrt2 / amag);
  const double ai_unit = is_lin_z ? 0.0 : (ay * inv_sqrt2 / amag);
  const double dt_sgn = (dt_half >= 0.0) ? 1.0 : -1.0;
  const double abs_dt_a = std::abs(dt_half) * amag;

  const std::size_t stride = n_pts;
  const int nthreads = std::max(1, cfg_.num_threads);
  const std::size_t* row_ptr = dip_row_ptr_.data();
  const std::size_t* col_idx = dip_col_idx_.data();
  const std::int8_t* q_type = dip_q_type_.data();
  const double* g1_val = ang_g1_val_.data();
  const double* g2_val = ang_g2_val_.data();

#ifdef _OPENMP
#pragma omp parallel num_threads(nthreads) if (nthreads > 1)
#endif
  {
#ifdef _OPENMP
    const int tid = (nthreads > 1) ? omp_get_thread_num() : 0;
#else
    const int tid = 0;
#endif
    cplx* base = vec_pool_[static_cast<std::size_t>(tid)].data();
    std::vector<double> jm_dyn;

#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
    for (std::size_t idx = 0; idx < n_pts; ++idx) {
      const std::size_t i1 = i1_start_ + idx / Nr;
      const std::size_t i2 = idx % Nr;
      const double r1 = static_cast<double>(i1 + 1) * cfg_.dr;
      const double r2 = static_cast<double>(i2 + 1) * cfg_.dr;
      const double g_sum = ang_g1_max_ / r1 + ang_g2_max_ / r2;
      const double R_ang = abs_dt_a * g_sum;
      if (R_ang <= 1e-16) continue;

      cplx* t_prev = base;
      cplx* t_curr = base + n_chan;
      cplx* t_next = base + 2 * n_chan;
      cplx* acc = base + 3 * n_chan;

      bool non_zero = false;
      for (std::size_t a = 0; a < n_chan; ++a) {
        const cplx val = phi_[a * stride + idx];
        t_prev[a] = val;
        if (val.real() != 0.0 || val.imag() != 0.0) non_zero = true;
      }
      if (!non_zero) continue;

      double jm_small[32];
      const double* jm_ptr = nullptr;
      std::size_t n_ord = 0;
      if (R_ang <= 1.0) {
        jm_small[0] = bessel_j_unit(0, R_ang);
        n_ord = 1;
        for (int m = 1; m <= 28; ++m) {
          const double jm = bessel_j_unit(m, R_ang);
          jm_small[n_ord++] = jm;
          if (2.0 * std::abs(jm) < 2.5e-16) break;
        }
        jm_ptr = jm_small;
      } else {
        bessel_j_all(R_ang, jm_dyn, 2.5e-16);
        jm_ptr = jm_dyn.data();
        n_ord = jm_dyn.size();
      }
      if (n_ord <= 1) continue;

      const double inv_g = dt_sgn / g_sum;
      const double w1 = inv_g / r1;
      const double w2 = inv_g / r2;

      // T_1 = Htilde_ang * T_0, where (H_ang)_{ab} = (-i) * (ar + i*ai) = +ai - i*ar
      for (std::size_t a = 0; a < n_chan; ++a) {
        double sr = 0.0, si = 0.0;
        const std::size_t p0 = row_ptr[a];
        const std::size_t p1 = row_ptr[a + 1];
        for (std::size_t p = p0; p < p1; ++p) {
          const double sc = w1 * g1_val[p] + w2 * g2_val[p];
          if (sc == 0.0) continue;
          const cplx v = t_prev[col_idx[p]];
          const double hr = sc * static_cast<double>(q_type[p]) * ai_unit;
          const double hi = -sc * ar_unit;
          sr += hr * v.real() - hi * v.imag();
          si += hr * v.imag() + hi * v.real();
        }
        t_curr[a] = cplx(sr, si);
      }

      const double j0 = jm_ptr[0];
      const double j1 = 2.0 * jm_ptr[1];
      for (std::size_t a = 0; a < n_chan; ++a) {
        acc[a] = cplx(j0 * t_prev[a].real() + j1 * t_curr[a].imag(),
                      j0 * t_prev[a].imag() - j1 * t_curr[a].real());
      }

      for (std::size_t m = 2; m < n_ord; ++m) {
        const double jm2 = 2.0 * jm_ptr[m];
        const unsigned m4 = static_cast<unsigned>(m & 3u);
        for (std::size_t a = 0; a < n_chan; ++a) {
          double sr = 0.0, si = 0.0;
          const std::size_t p0 = row_ptr[a];
          const std::size_t p1 = row_ptr[a + 1];
          for (std::size_t p = p0; p < p1; ++p) {
            const double sc = w1 * g1_val[p] + w2 * g2_val[p];
            if (sc == 0.0) continue;
            const cplx v = t_curr[col_idx[p]];
            const double hr = sc * static_cast<double>(q_type[p]) * ai_unit;
            const double hi = -sc * ar_unit;
            sr += hr * v.real() - hi * v.imag();
            si += hr * v.imag() + hi * v.real();
          }
          const double tnr = 2.0 * sr - t_prev[a].real();
          const double tni = 2.0 * si - t_prev[a].imag();
          t_next[a] = cplx(tnr, tni);
          switch (m4) {
            case 0u: acc[a] = cplx(acc[a].real() + jm2 * tnr, acc[a].imag() + jm2 * tni); break;
            case 1u: acc[a] = cplx(acc[a].real() + jm2 * tni, acc[a].imag() - jm2 * tnr); break;
            case 2u: acc[a] = cplx(acc[a].real() - jm2 * tnr, acc[a].imag() - jm2 * tni); break;
            default: acc[a] = cplx(acc[a].real() - jm2 * tni, acc[a].imag() + jm2 * tnr); break;
          }
        }
        cplx* tmp = t_prev;
        t_prev = t_curr;
        t_curr = t_next;
        t_next = tmp;
      }

      for (std::size_t a = 0; a < n_chan; ++a) {
        phi_[a * stride + idx] = acc[a];
      }
    }
  }
}

LINESHINE_NO_SLP
void Qprop2eEllipSolver::apply_vel_mix_on_slab(std::vector<cplx>& slab,
                                               bool is_e1_on_transposed,
                                               double ax, double ay, double az,
                                               double dt_sub) {
  const std::size_t Nr = cfg_.Nr;
  if (local_Nr_ == 0 || dt_sub == 0.0 || mix_blocks_.empty()) return;

  const bool is_lin_z = (cfg_.pol_mode == PolMode2e::LINEAR_Z);
  const double a_signed = is_lin_z ? az : std::hypot(ax, ay);
  if (std::abs(a_signed) < 1e-18) return;
  const double theta = is_lin_z ? 0.0 : std::atan2(ay, ax);

  const std::size_t stride = local_Nr_ * Nr;
  const std::size_t n_blks = mix_blocks_.size();
  const std::size_t total_jobs = n_blks * local_Nr_;
  const int nthreads = std::max(1, cfg_.num_threads);

  // Precompute per-block phase factors rot_p = sgn * exp(+i * M_p * theta)
  std::vector<std::vector<double>> cos_rot(n_blks), sin_rot(n_blks);
  std::vector<std::vector<std::size_t>> eff_chan(n_blks);
  for (std::size_t bi = 0; bi < n_blks; ++bi) {
    const auto& blk = mix_blocks_[bi];
    const std::size_t sz = blk.chan_idx.size();
    cos_rot[bi].resize(sz);
    sin_rot[bi].resize(sz);
    eff_chan[bi].resize(sz);
    for (std::size_t p = 0; p < sz; ++p) {
      const std::size_t a = blk.chan_idx[p];
      eff_chan[bi][p] = is_e1_on_transposed ? static_cast<std::size_t>(swap_idx_[a]) : a;
      const double sgn = is_e1_on_transposed ? swap_sign_[a] : 1.0;
      const double ang = static_cast<double>(blk.chan_M[p]) * theta;
      cos_rot[bi][p] = sgn * std::cos(ang);
      sin_rot[bi][p] = sgn * std::sin(ang);
    }
  }

#ifdef _OPENMP
#pragma omp parallel num_threads(nthreads) if (nthreads > 1)
#endif
  {
#ifdef _OPENMP
    const int tid = (nthreads > 1) ? omp_get_thread_num() : 0;
#else
    const int tid = 0;
#endif
    auto& scr = scr_pool_[static_cast<std::size_t>(tid)];
    cplx* buf = mix_buf_pool_[static_cast<std::size_t>(tid)].data();
    cplx* rot_buf = buf;
    cplx* mode_buf = buf + max_mix_block_ * Nr;

#ifdef _OPENMP
#pragma omp for schedule(dynamic, 1)
#endif
    for (std::size_t job = 0; job < total_jobs; ++job) {
      const std::size_t bi = job / local_Nr_;
      const std::size_t u = job % local_Nr_;
      const auto& blk = mix_blocks_[bi];
      const std::size_t sz = blk.chan_idx.size();
      const double* Q = blk.Q.data();
      const double* evals = blk.evals.data();
      const double* cr = cos_rot[bi].data();
      const double* si = sin_rot[bi].data();
      const std::size_t* ch_ids = eff_chan[bi].data();

      // 1. Gather & phase-rotate: rot_buf[p, i] = sgn * exp(+i M_p theta) * slab[c, u, i]
      bool any_nz = false;
      for (std::size_t p = 0; p < sz; ++p) {
        const cplx* src = &slab[ch_ids[p] * stride + u * Nr];
        cplx* dst = &rot_buf[p * Nr];
        const double c = cr[p], s = si[p];
        for (std::size_t i = 0; i < Nr; ++i) {
          const double xr = src[i].real(), xi = src[i].imag();
          if (xr != 0.0 || xi != 0.0) any_nz = true;
          dst[i] = cplx(c * xr - s * xi, c * xi + s * xr);
        }
      }
      if (!any_nz) continue;

      // 2. Transform to real X2 eigenbasis: mode_buf[k, i] = sum_p Q[p*sz + k] * rot_buf[p, i]
      for (std::size_t k = 0; k < sz; ++k) {
        cplx* mk = &mode_buf[k * Nr];
        std::fill(mk, mk + Nr, cplx(0.0, 0.0));
        for (std::size_t p = 0; p < sz; ++p) {
          const double qpk = Q[p * sz + k];
          if (qpk == 0.0) continue;
          const cplx* rp = &rot_buf[p * Nr];
          for (std::size_t i = 0; i < Nr; ++i) {
            mk[i] = cplx(mk[i].real() + qpk * rp[i].real(),
                         mk[i].imag() + qpk * rp[i].imag());
          }
        }
        // 3. Exact 4th-order unitary Simpson CN for exp(-i dt_sub * (a_signed*evals[k]) * (-i d/dr))
        const double lam = evals[k];
        if (std::abs(lam) > 1e-14) {
          const double c_step = 0.5 * dt_sub * a_signed * lam;
          apply_simpson_d1_cn(Nr, cfg_.dr, c_step, mk, scr);
        }
      }

      // 4. Inverse transform & inverse phase rotation back to slab
      for (std::size_t p = 0; p < sz; ++p) {
        cplx* dst = &slab[ch_ids[p] * stride + u * Nr];
        const double c = cr[p], s = si[p];
        const double* qrow = &Q[p * sz];
        for (std::size_t i = 0; i < Nr; ++i) {
          double yr = 0.0, yi = 0.0;
          for (std::size_t k = 0; k < sz; ++k) {
            const double qpk = qrow[k];
            const cplx mki = mode_buf[k * Nr + i];
            yr += qpk * mki.real();
            yi += qpk * mki.imag();
          }
          // multiply by sgn * exp(-i M_p theta) = (c - i*s)
          dst[i] = cplx(c * yr + s * yi, c * yi - s * yr);
        }
      }
    }
  }
}

// ============================================================================
// Radial Sweeps (Exact Single-Transpose Exchange-Symmetry ADI & Reference)
// ============================================================================

void Qprop2eEllipSolver::apply_radial_r1_sweep(cplx alpha) {
  const std::size_t Nr = cfg_.Nr;
  const std::size_t n_chan = channels_.size();
  const std::size_t stride = local_Nr_ * Nr;
  const double* pimag = (cfg_.imag_width > 0.0 && alpha.imag() != 0.0) ? pot1e_imag_.data() : nullptr;
  const int nthreads = std::max(1, cfg_.num_threads);

  const auto tt0 = std::chrono::steady_clock::now();
  transpose_slab(phi_, phi_T_);
  const auto tt1 = std::chrono::steady_clock::now();

  if (local_Nr_ > 0) {
    auto& pool = scr_pool_;
#ifdef _OPENMP
#pragma omp parallel for num_threads(nthreads) collapse(2) schedule(static) if (nthreads > 1)
#endif
    for (std::size_t a = 0; a < n_chan; ++a) {
      for (std::size_t u2 = 0; u2 < local_Nr_; ++u2) {
#ifdef _OPENMP
        const int tid = (nthreads > 1) ? omp_get_thread_num() : 0;
#else
        const int tid = 0;
#endif
        const int l1 = channels_[a].l1;
        apply_numerov_radial_cn(Nr, cfg_.dr, l1, cfg_.Z, alpha,
                                &pot1e_real_[static_cast<std::size_t>(l1) * Nr], pimag,
                                &phi_T_[a * stride + u2 * Nr], pool[static_cast<std::size_t>(tid)]);
      }
    }
  }

  const auto tt2 = std::chrono::steady_clock::now();
  transpose_slab(phi_T_, phi_);
  const auto tt3 = std::chrono::steady_clock::now();
  if (alpha.imag() != 0.0) {
    prof_transpose_ms_ += std::chrono::duration<double, std::milli>(tt1 - tt0).count() +
                          std::chrono::duration<double, std::milli>(tt3 - tt2).count();
    prof_r1_ms_ += std::chrono::duration<double, std::milli>(tt2 - tt1).count();
  }
}

void Qprop2eEllipSolver::apply_radial_r2_sweep(cplx alpha) {
  if (local_Nr_ == 0) return;
  const std::size_t Nr = cfg_.Nr;
  const std::size_t n_chan = channels_.size();
  const std::size_t stride = local_Nr_ * Nr;
  const double* pimag = (cfg_.imag_width > 0.0 && alpha.imag() != 0.0) ? pot1e_imag_.data() : nullptr;
  const int nthreads = std::max(1, cfg_.num_threads);

  auto& pool = scr_pool_;
#ifdef _OPENMP
#pragma omp parallel for num_threads(nthreads) collapse(2) schedule(static) if (nthreads > 1)
#endif
  for (std::size_t a = 0; a < n_chan; ++a) {
    for (std::size_t u1 = 0; u1 < local_Nr_; ++u1) {
#ifdef _OPENMP
      const int tid = (nthreads > 1) ? omp_get_thread_num() : 0;
#else
      const int tid = 0;
#endif
      const int l2 = channels_[a].l2;
      apply_numerov_radial_cn(Nr, cfg_.dr, l2, cfg_.Z, alpha,
                              &pot1e_real_[static_cast<std::size_t>(l2) * Nr], pimag,
                              &phi_[a * stride + u1 * Nr], pool[static_cast<std::size_t>(tid)]);
    }
  }
}

void Qprop2eEllipSolver::apply_radial_r1r2_symmetric(cplx alpha) {
  const std::size_t Nr = cfg_.Nr;
  const std::size_t n_chan = channels_.size();
  const std::size_t stride = local_Nr_ * Nr;
  const double* pimag = (cfg_.imag_width > 0.0 && alpha.imag() != 0.0) ? pot1e_imag_.data() : nullptr;
  const int nthreads = std::max(1, cfg_.num_threads);
  const bool record = (alpha.imag() != 0.0);

  const auto t0 = std::chrono::steady_clock::now();
  if (local_Nr_ > 0) {
    auto& pool = scr_pool_;
#ifdef _OPENMP
#pragma omp parallel for num_threads(nthreads) collapse(2) schedule(static) if (nthreads > 1)
#endif
    for (std::size_t a = 0; a < n_chan; ++a) {
      for (std::size_t u1 = 0; u1 < local_Nr_; ++u1) {
#ifdef _OPENMP
        const int tid = (nthreads > 1) ? omp_get_thread_num() : 0;
#else
        const int tid = 0;
#endif
        const int l2 = channels_[a].l2;
        apply_numerov_radial_cn(Nr, cfg_.dr, l2, cfg_.Z, alpha,
                                &pot1e_real_[static_cast<std::size_t>(l2) * Nr], pimag,
                                &phi_[a * stride + u1 * Nr], pool[static_cast<std::size_t>(tid)]);
      }
    }
  }
  const auto t1 = std::chrono::steady_clock::now();

  transpose_slab(phi_, phi_T_);
  const auto t2 = std::chrono::steady_clock::now();

  if (local_Nr_ > 0) {
    auto& pool = scr_pool_;
#ifdef _OPENMP
#pragma omp parallel for num_threads(nthreads) collapse(2) schedule(static) if (nthreads > 1)
#endif
    for (std::size_t a = 0; a < n_chan; ++a) {
      for (std::size_t u2 = 0; u2 < local_Nr_; ++u2) {
#ifdef _OPENMP
        const int tid = (nthreads > 1) ? omp_get_thread_num() : 0;
#else
        const int tid = 0;
#endif
        const int l1 = channels_[a].l1;
        apply_numerov_radial_cn(Nr, cfg_.dr, l1, cfg_.Z, alpha,
                                &pot1e_real_[static_cast<std::size_t>(l1) * Nr], pimag,
                                &phi_T_[a * stride + u2 * Nr], pool[static_cast<std::size_t>(tid)]);
      }
    }

#ifdef _OPENMP
#pragma omp parallel for num_threads(nthreads) schedule(static) if (nthreads > 1)
#endif
    for (std::size_t a = 0; a < n_chan; ++a) {
      const std::size_t b = static_cast<std::size_t>(swap_idx_[a]);
      const double sgn = swap_sign_[a];
      const cplx* src_p = &phi_T_[b * stride];
      cplx* dst_p = &phi_[a * stride];
      if (sgn > 0.0) {
        std::copy(src_p, src_p + stride, dst_p);
      } else {
        for (std::size_t k = 0; k < stride; ++k) dst_p[k] = -src_p[k];
      }
    }
  }
  const auto t3 = std::chrono::steady_clock::now();

  if (record) {
    prof_r2_ms_ += std::chrono::duration<double, std::milli>(t1 - t0).count();
    prof_transpose_ms_ += std::chrono::duration<double, std::milli>(t2 - t1).count();
    prof_r1_ms_ += std::chrono::duration<double, std::milli>(t3 - t2).count();
  }
}

void Qprop2eEllipSolver::apply_radial_r1r2_velocity(cplx alpha, double ax, double ay,
                                                    double az, double dt_full) {
  const std::size_t Nr = cfg_.Nr;
  const std::size_t n_chan = channels_.size();
  const std::size_t stride = local_Nr_ * Nr;
  const double* pimag = (cfg_.imag_width > 0.0 && alpha.imag() != 0.0) ? pot1e_imag_.data() : nullptr;
  const int nthreads = std::max(1, cfg_.num_threads);
  const double half_dt = 0.5 * dt_full;

  const auto t0 = std::chrono::steady_clock::now();
  // Electron-2 symmetric Strang on phi_: mix(dt/2) -> rad(dt) -> mix(dt/2)
  apply_vel_mix_on_slab(phi_, false, ax, ay, az, half_dt);
  if (local_Nr_ > 0) {
    auto& pool = scr_pool_;
#ifdef _OPENMP
#pragma omp parallel for num_threads(nthreads) collapse(2) schedule(static) if (nthreads > 1)
#endif
    for (std::size_t a = 0; a < n_chan; ++a) {
      for (std::size_t u1 = 0; u1 < local_Nr_; ++u1) {
#ifdef _OPENMP
        const int tid = (nthreads > 1) ? omp_get_thread_num() : 0;
#else
        const int tid = 0;
#endif
        const int l2 = channels_[a].l2;
        apply_numerov_radial_cn(Nr, cfg_.dr, l2, cfg_.Z, alpha,
                                &pot1e_real_[static_cast<std::size_t>(l2) * Nr], pimag,
                                &phi_[a * stride + u1 * Nr], pool[static_cast<std::size_t>(tid)]);
      }
    }
  }
  apply_vel_mix_on_slab(phi_, false, ax, ay, az, half_dt);
  const auto t1 = std::chrono::steady_clock::now();

  transpose_slab(phi_, phi_T_);
  const auto t2 = std::chrono::steady_clock::now();

  // Electron-1 symmetric Strang on phi_T_: mix(dt/2) -> rad(dt) -> mix(dt/2)
  apply_vel_mix_on_slab(phi_T_, true, ax, ay, az, half_dt);
  if (local_Nr_ > 0) {
    auto& pool = scr_pool_;
#ifdef _OPENMP
#pragma omp parallel for num_threads(nthreads) collapse(2) schedule(static) if (nthreads > 1)
#endif
    for (std::size_t a = 0; a < n_chan; ++a) {
      for (std::size_t u2 = 0; u2 < local_Nr_; ++u2) {
#ifdef _OPENMP
        const int tid = (nthreads > 1) ? omp_get_thread_num() : 0;
#else
        const int tid = 0;
#endif
        const int l1 = channels_[a].l1;
        apply_numerov_radial_cn(Nr, cfg_.dr, l1, cfg_.Z, alpha,
                                &pot1e_real_[static_cast<std::size_t>(l1) * Nr], pimag,
                                &phi_T_[a * stride + u2 * Nr], pool[static_cast<std::size_t>(tid)]);
      }
    }
  }
  apply_vel_mix_on_slab(phi_T_, true, ax, ay, az, half_dt);

  if (cfg_.radial_mode == RadialMode::SYM_1TRANS) {
    if (local_Nr_ > 0) {
#ifdef _OPENMP
#pragma omp parallel for num_threads(nthreads) schedule(static) if (nthreads > 1)
#endif
      for (std::size_t a = 0; a < n_chan; ++a) {
        const std::size_t b = static_cast<std::size_t>(swap_idx_[a]);
        const double sgn = swap_sign_[a];
        const cplx* src_p = &phi_T_[b * stride];
        cplx* dst_p = &phi_[a * stride];
        if (sgn > 0.0) {
          std::copy(src_p, src_p + stride, dst_p);
        } else {
          for (std::size_t k = 0; k < stride; ++k) dst_p[k] = -src_p[k];
        }
      }
    }
    const auto t3 = std::chrono::steady_clock::now();
    prof_r2_ms_ += std::chrono::duration<double, std::milli>(t1 - t0).count();
    prof_transpose_ms_ += std::chrono::duration<double, std::milli>(t2 - t1).count();
    prof_r1_ms_ += std::chrono::duration<double, std::milli>(t3 - t2).count();
  } else {
    const auto t3 = std::chrono::steady_clock::now();
    transpose_slab(phi_T_, phi_);
    const auto t4 = std::chrono::steady_clock::now();
    prof_r2_ms_ += std::chrono::duration<double, std::milli>(t1 - t0).count();
    prof_transpose_ms_ += std::chrono::duration<double, std::milli>(t2 - t1).count() +
                          std::chrono::duration<double, std::milli>(t4 - t3).count();
    prof_r1_ms_ += std::chrono::duration<double, std::milli>(t3 - t2).count();
  }
}

// ============================================================================
// Energy, Field Evaluation, Propagation & 6D Observables / Entanglement
// ============================================================================

double Qprop2eEllipSolver::field_free_energy() const {
  const std::size_t Nr = cfg_.Nr;
  const std::size_t n_chan = channels_.size();
  const std::size_t n_pts = local_Nr_ * Nr;
  const std::size_t stride = n_pts;
  const int nthreads = std::max(1, cfg_.num_threads);

  transpose_slab(phi_, phi_T_);

  double e_t1 = 0.0;
  if (local_Nr_ > 0) {
#ifdef _OPENMP
#pragma omp parallel num_threads(nthreads) reduction(+ : e_t1) if (nthreads > 1)
#endif
    {
      TridiagScratch scr;
      std::vector<cplx> Tphi(Nr);
#ifdef _OPENMP
#pragma omp for collapse(2) schedule(static)
#endif
      for (std::size_t a = 0; a < n_chan; ++a) {
        for (std::size_t u2 = 0; u2 < local_Nr_; ++u2) {
          const cplx* line = &phi_T_[a * stride + u2 * Nr];
          apply_numerov_kinetic(Nr, cfg_.dr, channels_[a].l1, cfg_.Z, line, Tphi.data(), scr);
          const double* v1 = &pot1e_real_[static_cast<std::size_t>(channels_[a].l1) * Nr];
          for (std::size_t i1 = 0; i1 < Nr; ++i1) {
            e_t1 += (std::conj(line[i1]) * (Tphi[i1] + v1[i1] * line[i1])).real();
          }
        }
      }
    }
  }

  double e_t2 = 0.0;
  if (local_Nr_ > 0) {
#ifdef _OPENMP
#pragma omp parallel num_threads(nthreads) reduction(+ : e_t2) if (nthreads > 1)
#endif
    {
      TridiagScratch scr;
      std::vector<cplx> Tphi(Nr);
#ifdef _OPENMP
#pragma omp for collapse(2) schedule(static)
#endif
      for (std::size_t a = 0; a < n_chan; ++a) {
        for (std::size_t u1 = 0; u1 < local_Nr_; ++u1) {
          const cplx* line = &phi_[a * stride + u1 * Nr];
          apply_numerov_kinetic(Nr, cfg_.dr, channels_[a].l2, cfg_.Z, line, Tphi.data(), scr);
          const double* v2 = &pot1e_real_[static_cast<std::size_t>(channels_[a].l2) * Nr];
          for (std::size_t i2 = 0; i2 < Nr; ++i2) {
            e_t2 += (std::conj(line[i2]) * (Tphi[i2] + v2[i2] * line[i2])).real();
          }
        }
      }
    }
  }

  double e_ee = 0.0;
  double den_n = 0.0;
  if (n_pts > 0) {
#ifdef _OPENMP
#pragma omp parallel num_threads(nthreads) reduction(+ : e_ee, den_n) if (nthreads > 1)
#endif
    {
      std::vector<double> Vblk(max_block_size_ * max_block_size_);
      std::vector<cplx> v_loc(max_block_size_);
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
      for (std::size_t idx = 0; idx < n_pts; ++idx) {
        const std::size_t i1 = i1_start_ + idx / Nr;
        const std::size_t i2 = idx % Nr;
        for (std::size_t b = 0; b < lm_blocks_.size(); ++b) {
          const std::size_t off = lm_blocks_[b].offset;
          const std::size_t nB = lm_blocks_[b].size;
          bool non_zero = false;
          for (std::size_t p = 0; p < nB; ++p) {
            const cplx z = phi_[(off + p) * stride + idx];
            v_loc[p] = z;
            const double nz = std::norm(z);
            den_n += nz;
            if (nz > 0.0) non_zero = true;
          }
          if (!non_zero || cfg_.vee_scale == 0.0) continue;
          eval_block_vee_matrix(b, i1, i2, Vblk.data());
          for (std::size_t p = 0; p < nB; ++p) {
            double diag_re = Vblk[p * nB + p] * std::norm(v_loc[p]);
            double off_re = 0.0;
            for (std::size_t q = p + 1; q < nB; ++q) {
              off_re += Vblk[p * nB + q] * (std::conj(v_loc[p]) * v_loc[q]).real();
            }
            e_ee += diag_re + 2.0 * off_re;
          }
        }
      }
    }
  }

  double sums[4] = {e_t1, e_t2, e_ee, den_n};
  comm_.allreduce_sum(sums, 4);
  return (sums[3] > 0.0) ? ((sums[0] + sums[1] + sums[2]) / sums[3]) : 0.0;
}

double Qprop2eEllipSolver::run_imaginary_time(std::size_t steps, double imag_dt) {
  enable_hardware_ftz_daz();
#ifdef _OPENMP
#pragma omp parallel num_threads(std::max(1, cfg_.num_threads))
  { enable_hardware_ftz_daz(); }
#endif
  const double half_dt = 0.5 * imag_dt;
  const cplx alpha_full(0.5 * imag_dt, 0.0);

  for (std::size_t ts = 0; ts < steps; ++ts) {
    apply_vee_half(true, half_dt);
    if (cfg_.radial_mode == RadialMode::SYM_1TRANS) {
      apply_radial_r1r2_symmetric(alpha_full);
    } else {
      apply_radial_r1_sweep(alpha_full);
      apply_radial_r2_sweep(alpha_full);
    }
    apply_vee_half(true, half_dt);
    if ((ts & 3) == 3) symmetrize();
    normalize();
  }
  symmetrize();
  normalize();
  return field_free_energy();
}

void Qprop2eEllipSolver::eval_vecpot_and_field(double t, double& ax, double& ay, double& az,
                                               double& ex, double& ey, double& ez) const {
  ax = ay = az = 0.0;
  ex = ey = ez = 0.0;
  if ((cfg_.E0 == 0.0 && cfg_.E02 == 0.0) || cfg_.omega <= 0.0 || t < 0.0) return;
  const double w = cfg_.omega;
  const double Tp = cfg_.n_cycles * (2.0 * PI / w);
  if (t > Tp) return;

  double env = 1.0;
  double denv = 0.0;
  if (cfg_.pulse == Pulse2e::SIN2 || cfg_.n_ramp <= 0.0 || 2.0 * cfg_.n_ramp >= cfg_.n_cycles) {
    const double phi_env = PI * t / Tp;
    const double s = std::sin(phi_env);
    env = s * s;
    denv = (PI / Tp) * std::sin(2.0 * phi_env);
  } else {
    const double Tramp = cfg_.n_ramp * (2.0 * PI / w);
    if (t < Tramp) {
      const double arg = 0.5 * PI * t / Tramp;
      const double s = std::sin(arg);
      env = s * s;
      denv = (0.5 * PI / Tramp) * std::sin(2.0 * arg);
    } else if (t > Tp - Tramp) {
      const double arg = 0.5 * PI * (Tp - t) / Tramp;
      const double s = std::sin(arg);
      env = s * s;
      denv = -(0.5 * PI / Tramp) * std::sin(2.0 * arg);
    }
  }

  if (cfg_.gauge == Gauge2e::VELOCITY) {
    // Exact zero-DC vector potential A(t) with E(t) = -dA/dt, bit-for-bit identical
    // to qprop1e Mode 44 SIN2_ELLIP / TRAPEZOID_ELLIP (and SO(3)-consistent LINEAR_Z).
    const double A0 = cfg_.E0 / w;
    const double ph1 = w * t + cfg_.cep;
    const double s1 = std::sin(ph1);
    const double c1 = std::cos(ph1);

    if (cfg_.pol_mode == PolMode2e::LINEAR_Z) {
      az = -A0 * env * s1;
      ez = +A0 * (denv * s1 + w * env * c1);
      if (cfg_.E02 != 0.0 && cfg_.omega2 > 0.0) {
        const double w2 = cfg_.omega2;
        const double A02 = cfg_.E02 / w2;
        const double ph2 = w2 * t + cfg_.cep2;
        const double s2 = std::sin(ph2);
        const double c2 = std::cos(ph2);
        az += -A02 * env * s2;
        ez += +A02 * (denv * s2 + w2 * env * c2);
      }
      return;
    }

    const double eps1 = cfg_.ellipticity;
    const double inv_n1 = 1.0 / std::sqrt(1.0 + eps1 * eps1);
    ax = -A0 * inv_n1 * env * s1;
    ay = +A0 * inv_n1 * eps1 * env * c1;
    ex = +A0 * inv_n1 * (denv * s1 + w * env * c1);
    ey = -A0 * inv_n1 * eps1 * (denv * c1 - w * env * s1);
    if (cfg_.E02 != 0.0 && cfg_.omega2 > 0.0) {
      const double w2 = cfg_.omega2;
      const double A02 = cfg_.E02 / w2;
      const double eps2 = cfg_.ellipticity2;
      const double inv_n2 = 1.0 / std::sqrt(1.0 + eps2 * eps2);
      const double ph2 = w2 * t + cfg_.cep2;
      const double s2 = std::sin(ph2);
      const double c2 = std::cos(ph2);
      ax += -A02 * inv_n2 * env * s2;
      ay += +A02 * inv_n2 * eps2 * env * c2;
      ex += +A02 * inv_n2 * (denv * s2 + w2 * env * c2);
      ey += -A02 * inv_n2 * eps2 * (denv * c2 - w2 * env * s2);
    }
    return;
  }

  // Length gauge: E(t) defined directly with smooth envelope f(t)
  if (cfg_.pol_mode == PolMode2e::LINEAR_Z) {
    double c = cfg_.E0 * std::cos(w * t + cfg_.cep);
    if (cfg_.E02 != 0.0 && cfg_.omega2 > 0.0) {
      c += cfg_.E02 * std::cos(cfg_.omega2 * t + cfg_.cep2);
    }
    ez = env * c;
    return;
  }

  // Constant peak intensity I = E0^2 across all ellipticities (Antoine et al. 1996 Eqs. 13-14)
  const double norm1 = 1.0 / std::sqrt(1.0 + cfg_.ellipticity * cfg_.ellipticity);
  const double ph1 = w * t + cfg_.cep;
  double cx = cfg_.E0 * norm1 * std::cos(ph1);
  double cy = cfg_.E0 * norm1 * cfg_.ellipticity * std::sin(ph1);
  if (cfg_.E02 != 0.0 && cfg_.omega2 > 0.0) {
    const double norm2 = 1.0 / std::sqrt(1.0 + cfg_.ellipticity2 * cfg_.ellipticity2);
    const double ph2 = cfg_.omega2 * t + cfg_.cep2;
    cx += cfg_.E02 * norm2 * std::cos(ph2);
    cy += cfg_.E02 * norm2 * cfg_.ellipticity2 * std::sin(ph2);
  }
  ex = env * cx;
  ey = env * cy;
}

void Qprop2eEllipSolver::eval_field(double t, double& ex, double& ey, double& ez) const {
  double ax = 0.0, ay = 0.0, az = 0.0;
  eval_vecpot_and_field(t, ax, ay, az, ex, ey, ez);
}

void Qprop2eEllipSolver::step_real_time(double t, double dt) {
  const double half_dt = 0.5 * dt;
  double ax_mid = 0.0, ay_mid = 0.0, az_mid = 0.0;
  double ex_mid = 0.0, ey_mid = 0.0, ez_mid = 0.0;
  eval_vecpot_and_field(t + half_dt, ax_mid, ay_mid, az_mid, ex_mid, ey_mid, ez_mid);
  const cplx alpha_half(0.0, 0.5 * dt);

  if (cfg_.gauge == Gauge2e::VELOCITY) {
    const auto c0 = std::chrono::steady_clock::now();
    apply_vee_half(false, half_dt);
    const auto c1 = std::chrono::steady_clock::now();
    apply_vel_ang_half(ax_mid, ay_mid, az_mid, half_dt);
    const auto c2 = std::chrono::steady_clock::now();
    apply_radial_r1r2_velocity(alpha_half, ax_mid, ay_mid, az_mid, dt);
    const auto c4b = std::chrono::steady_clock::now();
    apply_vel_ang_half(ax_mid, ay_mid, az_mid, half_dt);
    const auto c5 = std::chrono::steady_clock::now();
    apply_vee_half(false, half_dt);
    const auto c6 = std::chrono::steady_clock::now();

    prof_vee_ms_ += std::chrono::duration<double, std::milli>(c1 - c0).count() +
                    std::chrono::duration<double, std::milli>(c6 - c5).count();
    prof_dipole_ms_ += std::chrono::duration<double, std::milli>(c2 - c1).count() +
                       std::chrono::duration<double, std::milli>(c5 - c4b).count();
    return;
  }

  const auto c0 = std::chrono::steady_clock::now();
  apply_vee_half(false, half_dt);
  const auto c1 = std::chrono::steady_clock::now();
  apply_dipole_half(ex_mid, ey_mid, ez_mid, half_dt);
  const auto c2 = std::chrono::steady_clock::now();
  if (cfg_.radial_mode == RadialMode::SYM_1TRANS) {
    apply_radial_r1r2_symmetric(alpha_half);
  } else {
    apply_radial_r1_sweep(alpha_half);
    const auto c3 = std::chrono::steady_clock::now();
    apply_radial_r2_sweep(alpha_half);
    const auto c4 = std::chrono::steady_clock::now();
    prof_r2_ms_ += std::chrono::duration<double, std::milli>(c4 - c3).count();
  }
  const auto c4b = std::chrono::steady_clock::now();
  apply_dipole_half(ex_mid, ey_mid, ez_mid, half_dt);
  const auto c5 = std::chrono::steady_clock::now();
  apply_vee_half(false, half_dt);
  const auto c6 = std::chrono::steady_clock::now();

  prof_vee_ms_ += std::chrono::duration<double, std::milli>(c1 - c0).count() +
                  std::chrono::duration<double, std::milli>(c6 - c5).count();
  prof_dipole_ms_ += std::chrono::duration<double, std::milli>(c2 - c1).count() +
                     std::chrono::duration<double, std::milli>(c5 - c4b).count();
}

LINESHINE_NO_SLP
Qprop2eEllipSample Qprop2eEllipSolver::measure(double t, bool with_entanglement) const {
  Qprop2eEllipSample s;
  s.t = t;
  eval_vecpot_and_field(t, s.ax, s.ay, s.az, s.ex, s.ey, s.ez);
  s.norm = norm();

  const std::size_t Nr = cfg_.Nr;
  const std::size_t n_chan = channels_.size();
  const std::size_t stride = local_Nr_ * Nr;
  const double dr = cfg_.dr;
  const double dr2 = dr * dr;
  const int nthreads = std::max(1, cfg_.num_threads);

  if (has_initial_snapshot()) {
    double ov_re = 0.0, ov_im = 0.0;
    const std::size_t n = phi_.size();
#ifdef _OPENMP
#pragma omp parallel for num_threads(nthreads) reduction(+ : ov_re, ov_im) schedule(static) if (nthreads > 1 && n > 4096)
#endif
    for (std::size_t k = 0; k < n; ++k) {
      const double ar = phi0_[k].real(), ai = phi0_[k].imag();
      const double br = phi_[k].real(), bi = phi_[k].imag();
      ov_re += ar * br + ai * bi;
      ov_im += ar * bi - ai * br;
    }
    double ov_arr[2] = {ov_re, ov_im};
    comm_.allreduce_sum(ov_arr, 2);
    s.p_init = (ov_arr[0] * ov_arr[0] + ov_arr[1] * ov_arr[1]) * dr2 * dr2;
  } else {
    s.p_init = s.norm;
  }

  s.exch_residual = with_entanglement ? exchange_symmetry_residual() : -1.0;

  // Spatial core/continuum partition P_BB, P_BI, P_II
  double s_bb = 0.0, s_bi = 0.0, s_ii = 0.0;
  if (local_Nr_ > 0) {
    const double rc = cfg_.core_radius;
#ifdef _OPENMP
#pragma omp parallel for num_threads(nthreads) reduction(+ : s_bb, s_bi, s_ii) collapse(2) schedule(static) if (nthreads > 1 && local_Nr_ > 8)
#endif
    for (std::size_t a = 0; a < n_chan; ++a) {
      for (std::size_t u1 = 0; u1 < local_Nr_; ++u1) {
        const double r1 = static_cast<double>(i1_start_ + u1 + 1) * dr;
        const bool in1 = (r1 <= rc);
        const cplx* row = &phi_[a * stride + u1 * Nr];
        for (std::size_t i2 = 0; i2 < Nr; ++i2) {
          const double p = row[i2].real() * row[i2].real() + row[i2].imag() * row[i2].imag();
          const double r2 = static_cast<double>(i2 + 1) * dr;
          const bool in2 = (r2 <= rc);
          if (in1 && in2) s_bb += p;
          else if (in1 || in2) s_bi += p;
          else s_ii += p;
        }
      }
    }
  }
  double part[3] = {s_bb, s_bi, s_ii};
  comm_.allreduce_sum(part, 3);
  s.p_bb = part[0] * dr2;
  s.p_bi = part[1] * dr2;
  s.p_ii = part[2] * dr2;

  // O(N_chan) Sparse Dipole & Ehrenfest Acceleration
  double d_re = 0.0, d_im = 0.0;
  double a_re = 0.0, a_im = 0.0;
  if (local_Nr_ > 0) {
#ifdef _OPENMP
#pragma omp parallel for num_threads(nthreads) reduction(+ : d_re, d_im, a_re, a_im) schedule(static) if (nthreads > 1)
#endif
    for (std::size_t a = 0; a < n_chan; ++a) {
      const std::size_t p0 = obs_row_ptr_[a];
      const std::size_t p1 = obs_row_ptr_[a + 1];
      if (p0 == p1) continue;
      for (std::size_t p = p0; p < p1; ++p) {
        const std::size_t b = obs_col_idx_[p];
        const double d1 = obs_d1_val_[p];
        const double d2 = obs_d2_val_[p];
        for (std::size_t u1 = 0; u1 < local_Nr_; ++u1) {
          const double r1 = static_cast<double>(i1_start_ + u1 + 1) * dr;
          const double inv_r1_2 = 1.0 / (r1 * r1);
          const cplx* pa = &phi_[a * stride + u1 * Nr];
          const cplx* pb = &phi_[b * stride + u1 * Nr];
          for (std::size_t i2 = 0; i2 < Nr; ++i2) {
            const double r2 = static_cast<double>(i2 + 1) * dr;
            const double inv_r2_2 = 1.0 / (r2 * r2);
            const double ar = pa[i2].real(), ai = pa[i2].imag();
            const double br = pb[i2].real(), bi = pb[i2].imag();
            const double cr = ar * br + ai * bi;
            const double ci = ar * bi - ai * br;
            const double wd = d1 * r1 + d2 * r2;
            const double wa = -cfg_.Z * (d1 * inv_r1_2 + d2 * inv_r2_2);
            d_re += cr * wd;
            d_im += ci * wd;
            a_re += cr * wa;
            a_im += ci * wa;
          }
        }
      }
    }
  }
  double obs[4] = {d_re, d_im, a_re, a_im};
  comm_.allreduce_sum(obs, 4);

  if (cfg_.pol_mode == PolMode2e::LINEAR_Z) {
    s.dip_z = 2.0 * obs[0] * dr2;
    s.acc_z = 2.0 * obs[2] * dr2 - 2.0 * s.ez;
  } else {
    constexpr double sqrt2 = 1.41421356237309504880;
    // sqrt(2) * <Psi | r C_{-1} | Psi> = <x> - i <y>
    s.dip_x = sqrt2 * obs[0] * dr2;
    s.dip_y = -sqrt2 * obs[1] * dr2;
    s.acc_x = sqrt2 * obs[2] * dr2 - 2.0 * s.ex;
    s.acc_y = -sqrt2 * obs[3] * dr2 - 2.0 * s.ey;
  }

  // Exact distributed RDM linear entropy:
  //   ELLIP_XY: 2 exact z-parity sectors (l1+|m1| even/odd)
  //   LINEAR_Z: exact m1 = 0..lmax sectors (m2 = -m1, multiplicity 2 for m1 > 0)
  if (with_entanglement && s.norm > 1e-18) {
    double tr_rho2_local = 0.0;
    const int P = comm_.size;
    const int rank = comm_.rank;
    const int n_sectors = (cfg_.pol_mode == PolMode2e::LINEAR_Z) ? (cfg_.lmax + 1) : 2;

    for (int sec = 0; sec < n_sectors; ++sec) {
      int mult = 1;
      std::size_t nmu1 = 0, nmu2 = 0;
      std::vector<cplx> M_loc;
      build_rdm_sector_slab(sec, mult, nmu1, nmu2, M_loc);
      if (nmu1 == 0 || nmu2 == 0) continue;

      const std::size_t cols = nmu2 * Nr;
      const std::size_t rows_loc = nmu1 * local_Nr_;

      std::vector<std::size_t> act_loc;
      act_loc.reserve(rows_loc);
      for (std::size_t u = 0; u < rows_loc; ++u) {
        double rn = 0.0;
        const cplx* row = &M_loc[u * cols];
        for (std::size_t k = 0; k < cols; ++k) rn += std::norm(row[k]);
        if (rn > 0.0) act_loc.push_back(u);
      }

      const std::size_t Rloc = act_loc.size();
      double sum_diag = 0.0;
#ifdef _OPENMP
#pragma omp parallel for num_threads(nthreads) reduction(+ : sum_diag) schedule(dynamic, 4) if (nthreads > 1 && Rloc > 16)
#endif
      for (std::size_t iu = 0; iu < Rloc; ++iu) {
        const cplx* ru = &M_loc[act_loc[iu] * cols];
        for (std::size_t iv = iu; iv < Rloc; ++iv) {
          const cplx* rv = &M_loc[act_loc[iv] * cols];
          double dr_acc = 0.0, di_acc = 0.0;
          for (std::size_t k = 0; k < cols; ++k) {
            dr_acc += ru[k].real() * rv[k].real() + ru[k].imag() * rv[k].imag();
            di_acc += ru[k].imag() * rv[k].real() - ru[k].real() * rv[k].imag();
          }
          const double d2 = dr_acc * dr_acc + di_acc * di_acc;
          sum_diag += (iu == iv) ? d2 : (2.0 * d2);
        }
      }
      tr_rho2_local += static_cast<double>(mult) * sum_diag;

      if (P > 1) {
        const std::size_t max_L = (Nr + static_cast<std::size_t>(P) - 1) / static_cast<std::size_t>(P);
        std::vector<cplx> M_peer(nmu1 * max_L * cols);
        for (int q = 0; q < P; ++q) {
          const std::size_t rows_q = nmu1 * rank_local_Nr_[static_cast<std::size_t>(q)];
          if (rows_q == 0) continue;
          if (rank == q) std::copy(M_loc.begin(), M_loc.end(), M_peer.begin());
          comm_.bcast_bytes(M_peer.data(), rows_q * cols * sizeof(cplx), q);
          if (rank == q || Rloc == 0) continue;

          const int dist = (q - rank + P) % P;
          const bool handle_pair =
              (dist < (P + 1) / 2) || ((P % 2 == 0) && (dist == P / 2) && (rank < q));
          if (!handle_pair) continue;

          std::vector<std::size_t> act_peer;
          act_peer.reserve(rows_q);
          for (std::size_t v = 0; v < rows_q; ++v) {
            double rn = 0.0;
            const cplx* row = &M_peer[v * cols];
            for (std::size_t k = 0; k < cols; ++k) rn += std::norm(row[k]);
            if (rn > 0.0) act_peer.push_back(v);
          }
          const std::size_t Rpeer = act_peer.size();
          if (Rpeer == 0) continue;

          double sum_off = 0.0;
#ifdef _OPENMP
#pragma omp parallel for num_threads(nthreads) reduction(+ : sum_off) schedule(dynamic, 4) if (nthreads > 1 && Rloc > 8)
#endif
          for (std::size_t iu = 0; iu < Rloc; ++iu) {
            const cplx* ru = &M_loc[act_loc[iu] * cols];
            for (std::size_t iv = 0; iv < Rpeer; ++iv) {
              const cplx* rv = &M_peer[act_peer[iv] * cols];
              double dr_acc = 0.0, di_acc = 0.0;
              for (std::size_t k = 0; k < cols; ++k) {
                dr_acc += ru[k].real() * rv[k].real() + ru[k].imag() * rv[k].imag();
                di_acc += ru[k].imag() * rv[k].real() - ru[k].real() * rv[k].imag();
              }
              sum_off += 2.0 * (dr_acc * dr_acc + di_acc * di_acc);
            }
          }
          tr_rho2_local += static_cast<double>(mult) * sum_off;
        }
      }
    }

    comm_.allreduce_sum(&tr_rho2_local, 1);
    s.purity = tr_rho2_local / (s.norm * s.norm);
    s.s_lin = std::max(0.0, 1.0 - s.purity);
  }

  return s;
}

void Qprop2eEllipSolver::build_rdm_sector_slab(int sector_idx,
                                               int& out_mult,
                                               std::size_t& nmu1_act,
                                               std::size_t& nmu2_act,
                                               std::vector<cplx>& M_loc) const {
  out_mult = 1;
  nmu1_act = 0;
  nmu2_act = 0;
  M_loc.clear();

  const int lmax = cfg_.lmax;
  const int stride_m = 2 * lmax + 1;
  auto lm_key = [&](int l, int m) -> std::size_t {
    return static_cast<std::size_t>(l * stride_m + (m + lmax));
  };
  const std::size_t max_keys = static_cast<std::size_t>((lmax + 1) * stride_m);
  std::vector<int> mu1_map(max_keys, -1);
  std::vector<int> mu2_map(max_keys, -1);

  struct ActiveCG {
    std::size_t alpha;
    int idx1;
    int idx2;
    double cg;
  };
  std::vector<ActiveCG> terms;

  const std::size_t n_chan = channels_.size();
  if (cfg_.pol_mode == PolMode2e::LINEAR_Z) {
    // Exact M_L = 0 sector: m1 = sector_idx, m2 = -m1 (multiplicity 2 for m1 > 0)
    const int m1 = sector_idx;
    const int m2 = -m1;
    out_mult = (m1 == 0) ? 1 : 2;
    for (std::size_t a = 0; a < n_chan; ++a) {
      const auto& ch = channels_[a];
      if (std::abs(m1) > ch.l1 || std::abs(m2) > ch.l2) continue;
      const double cg = clebsch_gordan(ch.l1, m1, ch.l2, m2, ch.L, 0);
      if (std::abs(cg) <= 1e-15) continue;
      const std::size_t k1 = lm_key(ch.l1, m1);
      const std::size_t k2 = lm_key(ch.l2, m2);
      if (mu1_map[k1] < 0) mu1_map[k1] = static_cast<int>(nmu1_act++);
      if (mu2_map[k2] < 0) mu2_map[k2] = static_cast<int>(nmu2_act++);
      terms.push_back(ActiveCG{a, mu1_map[k1], mu2_map[k2], cg});
    }
  } else {
    // Exact z-reflection parity sector zpar = sector_idx in {0, 1}
    const int zpar = sector_idx;
    out_mult = 1;
    for (std::size_t a = 0; a < n_chan; ++a) {
      const auto& ch = channels_[a];
      for (int m1 = -ch.l1; m1 <= ch.l1; ++m1) {
        if (((ch.l1 + std::abs(m1)) & 1) != zpar) continue;
        const int m2 = ch.M - m1;
        if (std::abs(m2) > ch.l2) continue;
        if (((ch.l2 + std::abs(m2)) & 1) != zpar) continue;
        const double cg = clebsch_gordan(ch.l1, m1, ch.l2, m2, ch.L, ch.M);
        if (std::abs(cg) <= 1e-15) continue;
        const std::size_t k1 = lm_key(ch.l1, m1);
        const std::size_t k2 = lm_key(ch.l2, m2);
        if (mu1_map[k1] < 0) mu1_map[k1] = static_cast<int>(nmu1_act++);
        if (mu2_map[k2] < 0) mu2_map[k2] = static_cast<int>(nmu2_act++);
        terms.push_back(ActiveCG{a, mu1_map[k1], mu2_map[k2], cg});
      }
    }
  }

  if (terms.empty() || nmu1_act == 0 || nmu2_act == 0) {
    nmu1_act = 0;
    nmu2_act = 0;
    return;
  }

  const std::size_t Nr = cfg_.Nr;
  const std::size_t stride = local_Nr_ * Nr;
  const std::size_t cols = nmu2_act * Nr;
  const std::size_t rows_loc = nmu1_act * local_Nr_;
  M_loc.assign(rows_loc * cols, cplx(0.0, 0.0));
  if (local_Nr_ == 0) return;

  for (const auto& tm : terms) {
    const double w = cfg_.dr * tm.cg;
    const cplx* src = &phi_[tm.alpha * stride];
    const std::size_t r_off = static_cast<std::size_t>(tm.idx1) * local_Nr_;
    const std::size_t c_off = static_cast<std::size_t>(tm.idx2) * Nr;
    for (std::size_t u1 = 0; u1 < local_Nr_; ++u1) {
      cplx* dst_row = &M_loc[(r_off + u1) * cols + c_off];
      const cplx* src_row = &src[u1 * Nr];
      for (std::size_t i2 = 0; i2 < Nr; ++i2) {
        dst_row[i2] += w * src_row[i2];
      }
    }
  }
}

void Qprop2eEllipSolver::compute_schmidt_spectrum(int k_per_sector,
                                                  std::vector<double>& out_lambdas,
                                                  double& out_svn,
                                                  double& out_slin_from_schmidt) const {
  out_lambdas.clear();
  out_svn = 0.0;
  out_slin_from_schmidt = 0.0;

  const double norm_val = norm();
  if (norm_val <= 1e-18) return;

  const std::size_t Nr = cfg_.Nr;
  const int nthreads = std::max(1, cfg_.num_threads);
  const double inv_norm = 1.0 / norm_val;

  const int n_sectors = (cfg_.pol_mode == PolMode2e::LINEAR_Z) ? (cfg_.lmax + 1) : 2;
  std::vector<double> all_lams;
  for (int sec = 0; sec < n_sectors; ++sec) {
    int mult = 1;
    std::size_t nmu1 = 0, nmu2 = 0;
    std::vector<cplx> M_loc;
    build_rdm_sector_slab(sec, mult, nmu1, nmu2, M_loc);
    if (nmu1 == 0 || nmu2 == 0) continue;

    const std::size_t cols = nmu2 * Nr;
    const std::size_t rows_loc = nmu1 * local_Nr_;
    // In ELLIP_XY, each z-parity sector bundles ~O(lmax) magnetic sublevels, so scale subspace
    // proportionally to nmu2 to match the per-m1 accuracy of LINEAR_Z!
    const int base_k = (cfg_.pol_mode == PolMode2e::LINEAR_Z)
                           ? k_per_sector
                           : std::max<int>(k_per_sector, static_cast<int>(nmu2) * 5);
    const int Km = std::min<int>(static_cast<int>(cols), std::max(1, base_k));

    std::vector<std::vector<cplx>> W(static_cast<std::size_t>(Km),
                                     std::vector<cplx>(cols, cplx(0.0, 0.0)));
    const bool exact_full = (Km == static_cast<int>(cols));
    if (exact_full) {
      for (int k = 0; k < Km; ++k) W[static_cast<std::size_t>(k)][static_cast<std::size_t>(k)] = cplx(1.0, 0.0);
    } else {
      static constexpr double kSigmas[6] = {0.55, 1.0, 1.8, 3.2, 6.0, 12.0};
      for (int k = 0; k < Km; ++k) {
        const std::size_t imu = static_cast<std::size_t>(k) % nmu2;
        const int sub_k = k / static_cast<int>(nmu2);
        const std::size_t off = imu * Nr;
        if (sub_k < 6) {
          const double sig = kSigmas[sub_k];
          for (std::size_t i2 = 0; i2 < Nr; ++i2) {
            const double r = static_cast<double>(i2 + 1) * cfg_.dr;
            W[static_cast<std::size_t>(k)][off + i2] = cplx(r * std::exp(-r / sig), 0.0);
          }
        } else {
          const int mode = sub_k - 5;
          for (std::size_t i2 = 0; i2 < Nr; ++i2) {
            const double ang = static_cast<double>(mode) * PI * static_cast<double>(i2 + 1) /
                               static_cast<double>(Nr + 1);
            W[static_cast<std::size_t>(k)][off + i2] = cplx(std::sin(ang), 0.0);
          }
        }
      }
    }

    auto orthonormalize = [&](std::vector<std::vector<cplx>>& vecs) {
      for (int k = 0; k < Km; ++k) {
        auto& vk = vecs[static_cast<std::size_t>(k)];
        for (int pass = 0; pass < 2; ++pass) {
          for (int p = 0; p < k; ++p) {
            const auto& vp = vecs[static_cast<std::size_t>(p)];
            cplx dot(0.0, 0.0);
            for (std::size_t c = 0; c < cols; ++c) dot += std::conj(vp[c]) * vk[c];
            if (std::norm(dot) > 0.0) {
              for (std::size_t c = 0; c < cols; ++c) vk[c] -= dot * vp[c];
            }
          }
        }
        double n2 = 0.0;
        for (std::size_t c = 0; c < cols; ++c) n2 += std::norm(vk[c]);
        if (n2 > 1e-28) {
          const double inv = 1.0 / std::sqrt(n2);
          for (std::size_t c = 0; c < cols; ++c) vk[c] *= inv;
        } else {
          std::fill(vk.begin(), vk.end(), cplx(0.0, 0.0));
        }
      }
    };

    if (!exact_full) orthonormalize(W);

    std::vector<std::vector<cplx>> U_loc(static_cast<std::size_t>(Km),
                                         std::vector<cplx>(rows_loc, cplx(0.0, 0.0)));
    auto compute_U_loc = [&]() {
      if (rows_loc == 0) return;
#ifdef _OPENMP
#pragma omp parallel for num_threads(nthreads) schedule(static) if (nthreads > 1 && rows_loc > 32)
#endif
      for (std::size_t r = 0; r < rows_loc; ++r) {
        const cplx* mrow = &M_loc[r * cols];
        for (int k = 0; k < Km; ++k) {
          const cplx* wk = W[static_cast<std::size_t>(k)].data();
          cplx acc(0.0, 0.0);
          for (std::size_t c = 0; c < cols; ++c) acc += mrow[c] * wk[c];
          U_loc[static_cast<std::size_t>(k)][r] = acc;
        }
      }
    };

    const int n_iter = exact_full ? 0 : 7;
    if (n_iter > 0) {
      std::vector<double> Z_packed(static_cast<std::size_t>(Km) * cols * 2u, 0.0);
      for (int it = 0; it < n_iter; ++it) {
        compute_U_loc();
        std::fill(Z_packed.begin(), Z_packed.end(), 0.0);
        if (rows_loc > 0) {
#ifdef _OPENMP
#pragma omp parallel for num_threads(nthreads) schedule(static) if (nthreads > 1 && cols > 32)
#endif
          for (std::size_t c = 0; c < cols; ++c) {
            for (int k = 0; k < Km; ++k) {
              const cplx* uk = U_loc[static_cast<std::size_t>(k)].data();
              cplx acc(0.0, 0.0);
              for (std::size_t r = 0; r < rows_loc; ++r) acc += std::conj(M_loc[r * cols + c]) * uk[r];
              const std::size_t idx = (static_cast<std::size_t>(k) * cols + c) * 2u;
              Z_packed[idx] = acc.real() * inv_norm;
              Z_packed[idx + 1u] = acc.imag() * inv_norm;
            }
          }
        }
        comm_.allreduce_sum(Z_packed.data(), static_cast<int>(Z_packed.size()));
        for (int k = 0; k < Km; ++k) {
          cplx* wk = W[static_cast<std::size_t>(k)].data();
          for (std::size_t c = 0; c < cols; ++c) {
            const std::size_t idx = (static_cast<std::size_t>(k) * cols + c) * 2u;
            wk[c] = cplx(Z_packed[idx], Z_packed[idx + 1u]);
          }
        }
        orthonormalize(W);
      }
    }

    compute_U_loc();
    std::vector<double> H_packed(static_cast<std::size_t>(Km) * static_cast<std::size_t>(Km) * 2u, 0.0);
    if (rows_loc > 0) {
      for (int a = 0; a < Km; ++a) {
        const cplx* ua = U_loc[static_cast<std::size_t>(a)].data();
        for (int b = a; b < Km; ++b) {
          const cplx* ub = U_loc[static_cast<std::size_t>(b)].data();
          cplx dot(0.0, 0.0);
          for (std::size_t r = 0; r < rows_loc; ++r) dot += std::conj(ua[r]) * ub[r];
          dot *= inv_norm;
          const std::size_t ab = (static_cast<std::size_t>(a) * Km + b) * 2u;
          H_packed[ab] = dot.real();
          H_packed[ab + 1u] = dot.imag();
          if (b != a) {
            const std::size_t ba = (static_cast<std::size_t>(b) * Km + a) * 2u;
            H_packed[ba] = dot.real();
            H_packed[ba + 1u] = -dot.imag();
          }
        }
      }
    }
    comm_.allreduce_sum(H_packed.data(), static_cast<int>(H_packed.size()));

    std::vector<cplx> H(static_cast<std::size_t>(Km) * static_cast<std::size_t>(Km));
    for (int a = 0; a < Km; ++a) {
      for (int b = 0; b < Km; ++b) {
        const std::size_t idx = (static_cast<std::size_t>(a) * Km + b) * 2u;
        H[static_cast<std::size_t>(a) * Km + b] = cplx(H_packed[idx], H_packed[idx + 1u]);
      }
    }
    std::vector<double> evals_z;
    hermitian_eigenvalues_desc(Km, H, evals_z);
    for (double lam : evals_z) {
      if (lam > 1e-18) {
        for (int copy = 0; copy < mult; ++copy) all_lams.push_back(lam);
      }
    }
  }

  std::sort(all_lams.begin(), all_lams.end(), std::greater<double>());
  out_lambdas = std::move(all_lams);
  double sum_l2 = 0.0;
  double svn = 0.0;
  for (double lam : out_lambdas) {
    sum_l2 += lam * lam;
    if (lam > 1e-15) svn -= lam * std::log(lam);
  }
  out_svn = svn;
  out_slin_from_schmidt = std::max(0.0, 1.0 - sum_l2);
}

std::vector<double> Qprop2eEllipSolver::channel_populations() const {
  const std::size_t n_chan = channels_.size();
  const std::size_t stride = local_Nr_ * cfg_.Nr;
  std::vector<double> pops(n_chan, 0.0);
  for (std::size_t a = 0; a < n_chan; ++a) {
    double s = 0.0;
    const cplx* p = &phi_[a * stride];
    for (std::size_t k = 0; k < stride; ++k) s += std::norm(p[k]);
    pops[a] = s * cfg_.dr * cfg_.dr;
  }
  comm_.allreduce_sum(pops.data(), static_cast<int>(n_chan));
  return pops;
}

// ============================================================================
// Atomic Binary MPI-IO Checkpointing (Supports Lmax=0 -> Full 6D Expansion!)
// ============================================================================

void Qprop2eEllipSolver::save_checkpoint(const std::string& path,
                                         const CheckpointMetaEllip& meta) const {
  const std::string tmp_path = path + ".tmp";
  const std::size_t Nr = cfg_.Nr;
  const std::size_t n_chan = channels_.size();
  const std::size_t loc_stride = local_Nr_ * Nr;
  const std::size_t data_offset = CKPT_HEADER_BYTES + n_chan * sizeof(PackedChan);
  const std::size_t wf_bytes = n_chan * Nr * Nr * sizeof(cplx);
  const bool save_phi0 = meta.has_phi0 && has_initial_snapshot();

  PackedCkptHeader hdr{};
  std::memcpy(hdr.magic, CKPT_MAGIC, 8);
  hdr.version = CKPT_VERSION;
  hdr.flags = save_phi0 ? 1u : 0u;
  hdr.Nr = Nr;
  hdr.dr = cfg_.dr;
  hdr.Z = cfg_.Z;
  hdr.S = cfg_.S;
  hdr.lmax = cfg_.lmax;
  hdr.Lmax = cfg_.Lmax;
  hdr.Mmax = Mmax_eff_;
  hdr.Kmax = Kmax_;
  hdr.pol_mode = static_cast<std::int32_t>(cfg_.pol_mode);
  hdr.n_chan = n_chan;
  hdr.completed_imag_steps = meta.completed_imag_steps;
  hdr.completed_real_steps = meta.completed_real_steps;
  hdr.current_time = meta.current_time;
  hdr.imag_final_energy = meta.imag_final_energy;
  hdr.max_unitarity_drift = meta.max_unitarity_drift;

  if (comm_.rank == 0) {
    std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
    if (!ofs) throw std::runtime_error("Cannot open checkpoint temp file: " + tmp_path);
    ofs.write(reinterpret_cast<const char*>(&hdr), static_cast<std::streamsize>(sizeof(hdr)));
    for (const auto& ch : channels_) {
      PackedChan pc{ch.l1, ch.l2, ch.L, ch.M};
      ofs.write(reinterpret_cast<const char*>(&pc), static_cast<std::streamsize>(sizeof(pc)));
    }
    const std::size_t total_size = data_offset + (save_phi0 ? 2 * wf_bytes : wf_bytes);
    if (total_size > data_offset) {
      ofs.seekp(static_cast<std::streamoff>(total_size - 1));
      const char zero = 0;
      ofs.write(&zero, 1);
    }
    ofs.close();
  }
  comm_.barrier();

#ifdef USE_MPI
  if (comm_.use_native_mpi && comm_.size > 1) {
    MPI_File fh;
    if (MPI_File_open(comm_.mpi_comm, tmp_path.c_str(), MPI_MODE_WRONLY,
                      MPI_INFO_NULL, &fh) != MPI_SUCCESS) {
      throw std::runtime_error("MPI_File_open failed on save: " + tmp_path);
    }
    for (std::size_t a = 0; a < n_chan; ++a) {
      const MPI_Offset off = static_cast<MPI_Offset>(
          data_offset + (a * Nr + i1_start_) * Nr * sizeof(cplx));
      const double* src = (loc_stride > 0) ? reinterpret_cast<const double*>(&phi_[a * loc_stride]) : nullptr;
      MPI_File_write_at_all(fh, off, src, static_cast<int>(2 * loc_stride),
                            MPI_DOUBLE, MPI_STATUS_IGNORE);
    }
    if (save_phi0) {
      for (std::size_t a = 0; a < n_chan; ++a) {
        const MPI_Offset off = static_cast<MPI_Offset>(
            data_offset + wf_bytes + (a * Nr + i1_start_) * Nr * sizeof(cplx));
        const double* src = (loc_stride > 0) ? reinterpret_cast<const double*>(&phi0_[a * loc_stride]) : nullptr;
        MPI_File_write_at_all(fh, off, src, static_cast<int>(2 * loc_stride),
                              MPI_DOUBLE, MPI_STATUS_IGNORE);
      }
    }
    MPI_File_sync(fh);
    MPI_File_close(&fh);
    comm_.barrier();
  } else
#endif
  {
    for (int r = 0; r < comm_.size; ++r) {
      if (comm_.rank == r && loc_stride > 0) {
        std::fstream fs(tmp_path, std::ios::binary | std::ios::in | std::ios::out);
        if (!fs) throw std::runtime_error("Cannot open checkpoint slab for write: " + tmp_path);
        for (std::size_t a = 0; a < n_chan; ++a) {
          const std::size_t off = data_offset + (a * Nr + i1_start_) * Nr * sizeof(cplx);
          fs.seekp(static_cast<std::streamoff>(off));
          fs.write(reinterpret_cast<const char*>(&phi_[a * loc_stride]),
                   static_cast<std::streamsize>(loc_stride * sizeof(cplx)));
        }
        if (save_phi0) {
          for (std::size_t a = 0; a < n_chan; ++a) {
            const std::size_t off = data_offset + wf_bytes + (a * Nr + i1_start_) * Nr * sizeof(cplx);
            fs.seekp(static_cast<std::streamoff>(off));
            fs.write(reinterpret_cast<const char*>(&phi0_[a * loc_stride]),
                     static_cast<std::streamsize>(loc_stride * sizeof(cplx)));
          }
        }
        fs.flush();
      }
      comm_.barrier();
    }
  }

  if (comm_.rank == 0) {
    if (std::rename(tmp_path.c_str(), path.c_str()) != 0) {
      throw std::runtime_error("Atomic rename failed for checkpoint: " + path);
    }
  }
  comm_.barrier();
}

CheckpointMetaEllip Qprop2eEllipSolver::load_checkpoint(const std::string& path) {
  PackedCkptHeader hdr{};
  if (comm_.rank == 0) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) throw std::runtime_error("Cannot open checkpoint for read: " + path);
    ifs.read(reinterpret_cast<char*>(&hdr), static_cast<std::streamsize>(sizeof(hdr)));
    if (!ifs) throw std::runtime_error("Truncated checkpoint header: " + path);
  }
  comm_.bcast_bytes(&hdr, sizeof(hdr), 0);

  if (std::memcmp(hdr.magic, CKPT_MAGIC, 8) != 0 || hdr.version != CKPT_VERSION) {
    throw std::runtime_error("Invalid 6D checkpoint magic or version: " + path);
  }
  if (hdr.Nr != cfg_.Nr || std::abs(hdr.dr - cfg_.dr) > 1e-12 ||
      std::abs(hdr.Z - cfg_.Z) > 1e-12 || hdr.S != cfg_.S) {
    throw std::runtime_error("Checkpoint (Nr, dr, Z, S) mismatch");
  }
  if (hdr.lmax > cfg_.lmax || hdr.Lmax > cfg_.Lmax) {
    throw std::runtime_error("Checkpoint basis exceeds target solver basis");
  }

  const std::size_t saved_nc = static_cast<std::size_t>(hdr.n_chan);
  std::vector<PackedChan> ctable(saved_nc);
  if (comm_.rank == 0 && saved_nc > 0) {
    std::ifstream ifs(path, std::ios::binary);
    ifs.seekg(static_cast<std::streamoff>(CKPT_HEADER_BYTES));
    ifs.read(reinterpret_cast<char*>(ctable.data()),
             static_cast<std::streamsize>(saved_nc * sizeof(PackedChan)));
    if (!ifs) throw std::runtime_error("Truncated checkpoint channel table: " + path);
  }
  if (saved_nc > 0) comm_.bcast_bytes(ctable.data(), saved_nc * sizeof(PackedChan), 0);

  std::vector<int> chan_map(saved_nc, -1);
  for (std::size_t sa = 0; sa < saved_nc; ++sa) {
    for (std::size_t ca = 0; ca < channels_.size(); ++ca) {
      if (channels_[ca].l1 == ctable[sa].l1 &&
          channels_[ca].l2 == ctable[sa].l2 &&
          channels_[ca].L == ctable[sa].L &&
          channels_[ca].M == ctable[sa].M) {
        chan_map[sa] = static_cast<int>(ca);
        break;
      }
    }
    if (chan_map[sa] < 0) {
      throw std::runtime_error("Saved 6D checkpoint channel not found in target basis");
    }
  }

  const std::size_t Nr = cfg_.Nr;
  const std::size_t loc_stride = local_Nr_ * Nr;
  const std::size_t data_offset = CKPT_HEADER_BYTES + saved_nc * sizeof(PackedChan);
  const std::size_t saved_wf_bytes = saved_nc * Nr * Nr * sizeof(cplx);
  const bool saved_has_phi0 = ((hdr.flags & 1u) != 0u);

  std::fill(phi_.begin(), phi_.end(), cplx(0.0, 0.0));
  if (saved_has_phi0) phi0_.assign(phi_.size(), cplx(0.0, 0.0));
  else phi0_.clear();

#ifdef USE_MPI
  if (comm_.use_native_mpi && comm_.size > 1) {
    MPI_File fh;
    if (MPI_File_open(comm_.mpi_comm, path.c_str(), MPI_MODE_RDONLY,
                      MPI_INFO_NULL, &fh) != MPI_SUCCESS) {
      throw std::runtime_error("MPI_File_open failed on load: " + path);
    }
    for (std::size_t sa = 0; sa < saved_nc; ++sa) {
      const std::size_t ca = static_cast<std::size_t>(chan_map[sa]);
      const MPI_Offset off = static_cast<MPI_Offset>(
          data_offset + (sa * Nr + i1_start_) * Nr * sizeof(cplx));
      double* dst = (loc_stride > 0) ? reinterpret_cast<double*>(&phi_[ca * loc_stride]) : nullptr;
      MPI_File_read_at_all(fh, off, dst, static_cast<int>(2 * loc_stride),
                           MPI_DOUBLE, MPI_STATUS_IGNORE);
    }
    if (saved_has_phi0) {
      for (std::size_t sa = 0; sa < saved_nc; ++sa) {
        const std::size_t ca = static_cast<std::size_t>(chan_map[sa]);
        const MPI_Offset off = static_cast<MPI_Offset>(
            data_offset + saved_wf_bytes + (sa * Nr + i1_start_) * Nr * sizeof(cplx));
        double* dst = (loc_stride > 0) ? reinterpret_cast<double*>(&phi0_[ca * loc_stride]) : nullptr;
        MPI_File_read_at_all(fh, off, dst, static_cast<int>(2 * loc_stride),
                             MPI_DOUBLE, MPI_STATUS_IGNORE);
      }
    }
    MPI_File_close(&fh);
    comm_.barrier();
  } else
#endif
  {
    for (int r = 0; r < comm_.size; ++r) {
      if (comm_.rank == r && loc_stride > 0) {
        std::ifstream ifs(path, std::ios::binary);
        if (!ifs) throw std::runtime_error("Cannot open checkpoint slab for read: " + path);
        for (std::size_t sa = 0; sa < saved_nc; ++sa) {
          const std::size_t ca = static_cast<std::size_t>(chan_map[sa]);
          const std::size_t off = data_offset + (sa * Nr + i1_start_) * Nr * sizeof(cplx);
          ifs.seekg(static_cast<std::streamoff>(off));
          ifs.read(reinterpret_cast<char*>(&phi_[ca * loc_stride]),
                   static_cast<std::streamsize>(loc_stride * sizeof(cplx)));
        }
        if (saved_has_phi0) {
          for (std::size_t sa = 0; sa < saved_nc; ++sa) {
            const std::size_t ca = static_cast<std::size_t>(chan_map[sa]);
            const std::size_t off = data_offset + saved_wf_bytes + (sa * Nr + i1_start_) * Nr * sizeof(cplx);
            ifs.seekg(static_cast<std::streamoff>(off));
            ifs.read(reinterpret_cast<char*>(&phi0_[ca * loc_stride]),
                     static_cast<std::streamsize>(loc_stride * sizeof(cplx)));
          }
        }
      }
      comm_.barrier();
    }
  }

  CheckpointMetaEllip meta;
  meta.completed_imag_steps = hdr.completed_imag_steps;
  meta.completed_real_steps = hdr.completed_real_steps;
  meta.current_time = hdr.current_time;
  meta.imag_final_energy = hdr.imag_final_energy;
  meta.max_unitarity_drift = hdr.max_unitarity_drift;
  meta.saved_lmax = hdr.lmax;
  meta.saved_Lmax = hdr.Lmax;
  meta.saved_Mmax = hdr.Mmax;
  meta.saved_pol_mode = hdr.pol_mode;
  meta.saved_n_chan = saved_nc;
  meta.has_phi0 = saved_has_phi0;
  return meta;
}

// ============================================================================
// Real-Time Propagation Driver
// ============================================================================

Qprop2eEllipResult Qprop2eEllipSolver::run_real_time(std::size_t explicit_steps,
                                                     std::size_t sample_every,
                                                     std::size_t start_step,
                                                     double init_max_drift,
                                                     double imag_energy_for_ckpt) {
  enable_hardware_ftz_daz();
#ifdef _OPENMP
#pragma omp parallel num_threads(std::max(1, cfg_.num_threads))
  { enable_hardware_ftz_daz(); }
#endif
  Qprop2eEllipResult res;
  res.imag_final_energy = imag_energy_for_ckpt;
  res.vee_aux_bytes = vee_aux_bytes();
  res.local_wavefunc_bytes = local_wavefunc_bytes();

  std::size_t total_steps = explicit_steps;
  if (total_steps == 0) {
    const double Tp = (cfg_.omega > 0.0) ? (cfg_.n_cycles * 2.0 * PI / cfg_.omega) : 0.0;
    total_steps = static_cast<std::size_t>(std::ceil(Tp / cfg_.dt));
  }
  if (total_steps == 0) total_steps = 1;
  res.real_steps = total_steps;
  res.start_step = std::min(start_step, total_steps);

  if (sample_every > 0 && res.start_step == 0) {
    res.trace.reserve(total_steps / sample_every + 2);
    auto m0 = measure(0.0, true);
    m0.energy = field_free_energy();
    if (cfg_.vn_every > 0) {
      std::vector<double> tmp_lams;
      double slin_unused = 0.0;
      compute_schmidt_spectrum(cfg_.schmidt_k, tmp_lams, m0.s_vn, slin_unused);
    }
    res.trace.push_back(m0);
  }

  prof_vee_ms_ = 0.0;
  prof_dipole_ms_ = 0.0;
  prof_r1_ms_ = 0.0;
  prof_r2_ms_ = 0.0;
  prof_transpose_ms_ = 0.0;

  double max_drift = init_max_drift;
  std::size_t done_step = res.start_step;
  const auto t0 = std::chrono::steady_clock::now();

  for (std::size_t step = res.start_step; step < total_steps; ++step) {
    const double t = static_cast<double>(step) * cfg_.dt;
    step_real_time(t, cfg_.dt);
    done_step = step + 1;

    if (sample_every > 0 && (done_step % sample_every == 0 || done_step == total_steps)) {
      const bool do_ent = (done_step == total_steps) ||
                          (cfg_.ent_every > 0 && ((done_step / sample_every) % cfg_.ent_every == 0));
      auto m = measure(static_cast<double>(done_step) * cfg_.dt, do_ent);
      if (cfg_.vn_every > 0 && done_step < total_steps &&
          ((done_step / sample_every) % cfg_.vn_every == 0)) {
        std::vector<double> tmp_lams;
        double slin_unused = 0.0;
        compute_schmidt_spectrum(cfg_.schmidt_k, tmp_lams, m.s_vn, slin_unused);
      }
      max_drift = std::max(max_drift, std::abs(1.0 - m.norm));
      res.trace.push_back(m);
    }

    const bool periodic_ckpt =
        (!cfg_.save_ckpt_path.empty() && cfg_.ckpt_every > 0 && (done_step % cfg_.ckpt_every == 0));
    bool hit_wall_limit = false;
    if (cfg_.max_wall_sec > 0.0 && done_step < total_steps) {
      double elapsed_s = 0.0;
      if (comm_.rank == 0) {
        elapsed_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      }
      comm_.bcast_bytes(&elapsed_s, sizeof(double), 0);
      if (elapsed_s >= cfg_.max_wall_sec) hit_wall_limit = true;
    }

    if (periodic_ckpt || hit_wall_limit) {
      CheckpointMetaEllip meta;
      meta.completed_imag_steps = cfg_.imag_steps;
      meta.completed_real_steps = done_step;
      meta.current_time = static_cast<double>(done_step) * cfg_.dt;
      meta.imag_final_energy = imag_energy_for_ckpt;
      meta.max_unitarity_drift = max_drift;
      meta.has_phi0 = !phi0_.empty();
      if (!cfg_.save_ckpt_path.empty()) save_checkpoint(cfg_.save_ckpt_path, meta);
      if (hit_wall_limit) {
        res.stopped_early = true;
        break;
      }
    }
  }

  const auto t1 = std::chrono::steady_clock::now();
  res.real_wall_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
  res.wall_vee_ms = prof_vee_ms_;
  res.wall_dipole_ms = prof_dipole_ms_;
  res.wall_r1_ms = prof_r1_ms_;
  res.wall_r2_ms = prof_r2_ms_;
  res.wall_transpose_ms = prof_transpose_ms_;
  res.completed_steps = done_step;

  const auto m_fin = measure(static_cast<double>(done_step) * cfg_.dt, true);
  std::vector<double> fin_lams;
  double slin_sch = 0.0;
  compute_schmidt_spectrum(cfg_.schmidt_k, fin_lams, res.final_s_vn, slin_sch);
  res.final_k_eff = (m_fin.purity > 1e-15) ? (1.0 / m_fin.purity) : 1.0;
  if (sample_every > 0 && !res.trace.empty() &&
      std::abs(res.trace.back().t - static_cast<double>(done_step) * cfg_.dt) < 1e-12) {
    res.trace.back().s_vn = res.final_s_vn;
  }
  res.final_norm = m_fin.norm;
  res.final_energy = field_free_energy();
  res.final_exch_residual = m_fin.exch_residual;
  res.max_unitarity_drift = std::max(max_drift, std::abs(1.0 - res.final_norm));
  res.final_s_lin = m_fin.s_lin;
  res.final_p_bb = m_fin.p_bb;
  res.final_p_bi = m_fin.p_bi;
  res.final_p_ii = m_fin.p_ii;

  if (!cfg_.save_ckpt_path.empty() && !res.stopped_early) {
    CheckpointMetaEllip meta;
    meta.completed_imag_steps = cfg_.imag_steps;
    meta.completed_real_steps = done_step;
    meta.current_time = static_cast<double>(done_step) * cfg_.dt;
    meta.imag_final_energy = imag_energy_for_ckpt;
    meta.max_unitarity_drift = res.max_unitarity_drift;
    meta.has_phi0 = !phi0_.empty();
    save_checkpoint(cfg_.save_ckpt_path, meta);
  }
  return res;
}

void Qprop2eEllipSolver::diff_against(const Qprop2eEllipSolver& other, double& max_abs,
                                      double& l2_rel) const {
  if (phi_.size() != other.phi_.size()) {
    throw std::invalid_argument("6D 2e wavefunction sizes differ");
  }
  max_abs = 0.0;
  double num = 0.0, den = 0.0;
  for (std::size_t i = 0; i < phi_.size(); ++i) {
    const double d = std::abs(phi_[i] - other.phi_[i]);
    if (d > max_abs) max_abs = d;
    num += d * d;
    den += std::norm(other.phi_[i]);
  }
  comm_.allreduce_max(&max_abs, 1);
  double nd[2] = {num, den};
  comm_.allreduce_sum(nd, 2);
  l2_rel = (nd[1] > 0.0) ? std::sqrt(nd[0] / nd[1]) : std::sqrt(nd[0]);
}

} // namespace lineshine
