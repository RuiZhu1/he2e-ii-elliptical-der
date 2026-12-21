#include "qprop2e_ellip.hpp"

#include <chrono>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {
using namespace lineshine;

void print_usage() {
  std::cerr << "Usage: qprop2e_ellip [options]\n"
            << "  --Nr N --dr H --Z Z --S 0|1 --lmax L --Lmax L --Mmax M --Kmax K\n"
            << "  --pol-mode ellip_xy|linear_z --gauge velocity|length --ellipticity EPS\n"
            << "  --imag-width W --imag-vmax V --imag-order P\n"
            << "  --pulse sin2|trapezoid --omega W --E0 E --cycles NC --ramp NR --cep PHI\n"
            << "  --omega2 W2 --E02 E2 --ellip2 EPS2 --cep2 PHI2\n"
            << "  --dt DT --steps S --imag-steps NS --imag-dt DT --gs-only\n"
            << "  --threads P --emulate-mpi R --vee-scale S --radial-mode sym_1trans|two_trans\n"
            << "  --save-ckpt PATH --save-gs-ckpt PATH --load-ckpt PATH --ckpt-every K --max-wall-sec SEC\n"
            << "  --core-radius RC --schmidt-k K --ent-every K --vn-every K\n"
            << "  --trace-csv PATH --sample-every K\n";
}

PolMode2e parse_pol_mode(const std::string& s) {
  if (s == "ellip_xy") return PolMode2e::ELLIP_XY;
  if (s == "linear_z") return PolMode2e::LINEAR_Z;
  throw std::invalid_argument("Unknown --pol-mode: " + s);
}

Gauge2e parse_gauge(const std::string& s) {
  if (s == "velocity" || s == "vel") return Gauge2e::VELOCITY;
  if (s == "length" || s == "len") return Gauge2e::LENGTH;
  throw std::invalid_argument("Unknown --gauge: " + s);
}

RadialMode parse_radial_mode(const std::string& s) {
  if (s == "sym_1trans") return RadialMode::SYM_1TRANS;
  if (s == "two_trans") return RadialMode::TWO_TRANS;
  throw std::invalid_argument("Unknown --radial-mode: " + s);
}

Pulse2e parse_pulse(const std::string& s) {
  if (s == "sin2") return Pulse2e::SIN2;
  if (s == "trapezoid") return Pulse2e::TRAPEZOID;
  throw std::invalid_argument("Unknown --pulse: " + s);
}

void write_trace_csv(const std::string& trace_csv,
                     const std::vector<Qprop2eEllipSample>& samples,
                     std::size_t start_step,
                     double dt) {
  if (trace_csv.empty() || samples.empty()) return;

  std::vector<std::string> kept;
  if (start_step > 0) {
    std::ifstream ifs(trace_csv);
    if (ifs) {
      std::string line;
      bool first = true;
      const double t_cut = static_cast<double>(start_step) * dt + 1e-12;
      while (std::getline(ifs, line)) {
        if (line.empty()) continue;
        if (first) { first = false; continue; }
        std::stringstream ss(line);
        double tv = 0.0;
        if ((ss >> tv) && tv <= t_cut) kept.push_back(line);
      }
    }
  }

  std::ofstream ofs(trace_csv, std::ios::trunc);
  ofs << std::setprecision(16);
  ofs << "t,ax,ay,az,ex,ey,ez,norm,p_init,exch_residual,dip_x,dip_y,dip_z,acc_x,acc_y,acc_z,purity,s_lin,s_vn,p_bb,p_bi,p_ii\n";
  for (const auto& l : kept) ofs << l << "\n";
  for (const auto& s : samples) {
    ofs << s.t << "," << s.ax << "," << s.ay << "," << s.az << ","
        << s.ex << "," << s.ey << "," << s.ez << ","
        << s.norm << "," << s.p_init << "," << s.exch_residual << ","
        << s.dip_x << "," << s.dip_y << "," << s.dip_z << ","
        << s.acc_x << "," << s.acc_y << "," << s.acc_z << ","
        << s.purity << "," << s.s_lin << "," << s.s_vn << ","
        << s.p_bb << "," << s.p_bi << "," << s.p_ii << "\n";
  }
}

struct Summary {
  std::size_t n_chan = 0;
  std::size_t n_lm_blocks = 0;
  std::size_t n_dip_nnz = 0;
  std::size_t total_unknowns = 0;
  std::size_t vee_aux_bytes = 0;
  double imag_energy = 0.0;
  double imag_wall_ms = 0.0;
  double gs_s_vn = 0.0;
  Qprop2eEllipSample m_gs;
  Qprop2eEllipResult res;
  std::vector<double> channel_pops;
};

} // namespace

int main(int argc, char** argv) {
#ifdef USE_MPI
  int provided = 0;
  MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
#endif
  const Comm2e world_comm = Comm2e::world_or_self();

  Qprop2eEllipConfig cfg;
  std::size_t explicit_steps = 0;
  std::size_t sample_every = 1;
  int emulate_mpi = 1;
  bool gs_only = false;
  std::string load_ckpt_path;
  std::string save_gs_ckpt_path;
  std::string trace_csv;

  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    auto need_val = [&](const std::string& name) -> std::string {
      if (i + 1 >= argc) {
        if (world_comm.rank == 0) std::cerr << "Missing value for " << name << "\n";
        std::exit(2);
      }
      return argv[++i];
    };
    if (arg == "--help" || arg == "-h") {
      if (world_comm.rank == 0) print_usage();
#ifdef USE_MPI
      MPI_Finalize();
#endif
      return 0;
    }
    else if (arg == "--Nr") cfg.Nr = static_cast<std::size_t>(std::stoul(need_val(arg)));
    else if (arg == "--dr") cfg.dr = std::stod(need_val(arg));
    else if (arg == "--Z") cfg.Z = std::stod(need_val(arg));
    else if (arg == "--S") cfg.S = std::stoi(need_val(arg));
    else if (arg == "--lmax") cfg.lmax = std::stoi(need_val(arg));
    else if (arg == "--Lmax") cfg.Lmax = std::stoi(need_val(arg));
    else if (arg == "--Mmax") cfg.Mmax = std::stoi(need_val(arg));
    else if (arg == "--Kmax") cfg.Kmax = std::stoi(need_val(arg));
    else if (arg == "--pol-mode") cfg.pol_mode = parse_pol_mode(need_val(arg));
    else if (arg == "--gauge") cfg.gauge = parse_gauge(need_val(arg));
    else if (arg == "--ellipticity") cfg.ellipticity = std::stod(need_val(arg));
    else if (arg == "--imag-width") cfg.imag_width = std::stod(need_val(arg));
    else if (arg == "--imag-vmax") cfg.imag_vmax = std::stod(need_val(arg));
    else if (arg == "--imag-order") cfg.imag_order = std::stoi(need_val(arg));
    else if (arg == "--pulse") cfg.pulse = parse_pulse(need_val(arg));
    else if (arg == "--omega") cfg.omega = std::stod(need_val(arg));
    else if (arg == "--E0") cfg.E0 = std::stod(need_val(arg));
    else if (arg == "--cycles") cfg.n_cycles = std::stod(need_val(arg));
    else if (arg == "--ramp") cfg.n_ramp = std::stod(need_val(arg));
    else if (arg == "--cep") cfg.cep = std::stod(need_val(arg));
    else if (arg == "--omega2") cfg.omega2 = std::stod(need_val(arg));
    else if (arg == "--E02") cfg.E02 = std::stod(need_val(arg));
    else if (arg == "--ellip2") cfg.ellipticity2 = std::stod(need_val(arg));
    else if (arg == "--cep2") cfg.cep2 = std::stod(need_val(arg));
    else if (arg == "--dt") cfg.dt = std::stod(need_val(arg));
    else if (arg == "--steps") explicit_steps = static_cast<std::size_t>(std::stoul(need_val(arg)));
    else if (arg == "--imag-steps") cfg.imag_steps = static_cast<std::size_t>(std::stoul(need_val(arg)));
    else if (arg == "--imag-dt") cfg.imag_dt = std::stod(need_val(arg));
    else if (arg == "--gs-only") gs_only = true;
    else if (arg == "--threads") cfg.num_threads = std::stoi(need_val(arg));
    else if (arg == "--emulate-mpi") emulate_mpi = std::max(1, std::stoi(need_val(arg)));
    else if (arg == "--vee-scale") cfg.vee_scale = std::stod(need_val(arg));
    else if (arg == "--radial-mode") cfg.radial_mode = parse_radial_mode(need_val(arg));
    else if (arg == "--save-ckpt") cfg.save_ckpt_path = need_val(arg);
    else if (arg == "--save-gs-ckpt") save_gs_ckpt_path = need_val(arg);
    else if (arg == "--load-ckpt") load_ckpt_path = need_val(arg);
    else if (arg == "--ckpt-every") cfg.ckpt_every = static_cast<std::size_t>(std::stoul(need_val(arg)));
    else if (arg == "--max-wall-sec") cfg.max_wall_sec = std::stod(need_val(arg));
    else if (arg == "--core-radius") cfg.core_radius = std::stod(need_val(arg));
    else if (arg == "--schmidt-k") cfg.schmidt_k = std::max(1, std::stoi(need_val(arg)));
    else if (arg == "--ent-every") cfg.ent_every = static_cast<std::size_t>(std::stoul(need_val(arg)));
    else if (arg == "--vn-every") cfg.vn_every = static_cast<std::size_t>(std::stoul(need_val(arg)));
    else if (arg == "--trace-csv") trace_csv = need_val(arg);
    else if (arg == "--sample-every") sample_every = static_cast<std::size_t>(std::stoul(need_val(arg)));
    else {
      if (world_comm.rank == 0) std::cerr << "Unknown argument: " << arg << "\n";
#ifdef USE_MPI
      MPI_Finalize();
#endif
      return 2;
    }
  }

  try {
    const int eff_ranks = (world_comm.size > 1) ? world_comm.size : emulate_mpi;
    Summary summary;

    auto run_on_comm = [&](const Comm2e& comm) {
      Qprop2eEllipSolver solver(cfg, comm);
      std::size_t start_step = 0;
      double init_drift = 0.0;
      double imag_e = 0.0;
      double imag_ms = 0.0;

      if (!load_ckpt_path.empty()) {
        const auto meta = solver.load_checkpoint(load_ckpt_path);
        imag_e = meta.imag_final_energy;
        start_step = static_cast<std::size_t>(meta.completed_real_steps);
        init_drift = meta.max_unitarity_drift;
        if (start_step == 0 && !solver.has_initial_snapshot()) {
          solver.snapshot_initial_state();
        }
      } else {
        solver.init_helium_trial();
        if (cfg.imag_steps > 0) {
          const auto t0 = std::chrono::steady_clock::now();
          imag_e = solver.run_imaginary_time(cfg.imag_steps, cfg.imag_dt);
          const auto t1 = std::chrono::steady_clock::now();
          imag_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        } else {
          imag_e = solver.field_free_energy();
        }
        solver.snapshot_initial_state();
      }

      if (!save_gs_ckpt_path.empty()) {
        CheckpointMetaEllip meta;
        meta.completed_imag_steps = cfg.imag_steps;
        meta.completed_real_steps = 0;
        meta.current_time = 0.0;
        meta.imag_final_energy = imag_e;
        meta.max_unitarity_drift = 0.0;
        meta.has_phi0 = true;
        solver.save_checkpoint(save_gs_ckpt_path, meta);
      }

      const auto m_gs = solver.measure(0.0, true);
      std::vector<double> gs_lams;
      double gs_svn = 0.0, gs_slin = 0.0;
      solver.compute_schmidt_spectrum(cfg.schmidt_k, gs_lams, gs_svn, gs_slin);

      Qprop2eEllipResult res;
      if (!gs_only) {
        res = solver.run_real_time(explicit_steps, sample_every, start_step, init_drift, imag_e);
      } else {
        res.imag_final_energy = imag_e;
        res.final_norm = m_gs.norm;
        res.final_energy = imag_e;
        res.final_exch_residual = m_gs.exch_residual;
        res.final_s_lin = m_gs.s_lin;
        res.final_s_vn = gs_svn;
        res.final_p_bb = m_gs.p_bb;
        res.final_p_bi = m_gs.p_bi;
        res.final_p_ii = m_gs.p_ii;
        res.vee_aux_bytes = solver.vee_aux_bytes();
      }

      const auto pops = solver.channel_populations();
      if (comm.rank == 0) {
        summary.n_chan = solver.num_channels();
        summary.n_lm_blocks = solver.lm_blocks().size();
        summary.n_dip_nnz = solver.num_dip_nnz();
        summary.total_unknowns = solver.total_unknowns();
        summary.vee_aux_bytes = solver.vee_aux_bytes();
        summary.imag_energy = imag_e;
        summary.imag_wall_ms = imag_ms;
        summary.gs_s_vn = gs_svn;
        summary.m_gs = m_gs;
        summary.res = std::move(res);
        summary.channel_pops = pops;
        if (!gs_only && !trace_csv.empty()) {
          write_trace_csv(trace_csv, summary.res.trace, start_step, cfg.dt);
        }
      }
    };

    if (world_comm.size > 1 || emulate_mpi == 1) {
      run_on_comm(world_comm);
    } else {
      SharedMpiHub hub(emulate_mpi);
      std::vector<std::thread> workers;
      std::exception_ptr err = nullptr;
      std::mutex err_mtx;
      for (int r = 0; r < emulate_mpi; ++r) {
        workers.emplace_back([&, r]() {
          try {
            Comm2e c;
            c.rank = r;
            c.size = emulate_mpi;
            c.hub = &hub;
            run_on_comm(c);
          } catch (...) {
            std::lock_guard<std::mutex> lk(err_mtx);
            if (!err) err = std::current_exception();
          }
        });
      }
      for (auto& w : workers) w.join();
      if (err) std::rethrow_exception(err);
    }

    if (world_comm.rank == 0) {
      std::cout << std::setprecision(16);
      std::cout << "{\n"
                << "  \"pol_mode\": \"" << to_string(cfg.pol_mode) << "\",\n"
                << "  \"gauge\": \"" << to_string(cfg.gauge) << "\",\n"
                << "  \"Nr\": " << cfg.Nr << ",\n"
                << "  \"dr\": " << cfg.dr << ",\n"
                << "  \"Z\": " << cfg.Z << ",\n"
                << "  \"S\": " << cfg.S << ",\n"
                << "  \"lmax\": " << cfg.lmax << ",\n"
                << "  \"Lmax\": " << cfg.Lmax << ",\n"
                << "  \"Mmax\": " << ((cfg.pol_mode == PolMode2e::LINEAR_Z) ? 0 : ((cfg.Mmax >= 0) ? std::min(cfg.Mmax, cfg.Lmax) : cfg.Lmax)) << ",\n"
                << "  \"Kmax\": " << ((cfg.Kmax >= 0) ? cfg.Kmax : 2 * cfg.lmax) << ",\n"
                << "  \"n_chan\": " << summary.n_chan << ",\n"
                << "  \"n_lm_blocks\": " << summary.n_lm_blocks << ",\n"
                << "  \"n_dip_nnz\": " << summary.n_dip_nnz << ",\n"
                << "  \"total_unknowns\": " << summary.total_unknowns << ",\n"
                << "  \"mpi_ranks\": " << eff_ranks << ",\n"
                << "  \"threads_per_rank\": " << cfg.num_threads << ",\n"
                << "  \"ellipticity\": " << cfg.ellipticity << ",\n"
                << "  \"E0\": " << cfg.E0 << ",\n"
                << "  \"omega\": " << cfg.omega << ",\n"
                << "  \"vee_scale\": " << cfg.vee_scale << ",\n"
                << "  \"radial_mode\": \"" << to_string(cfg.radial_mode) << "\",\n"
                << "  \"vee_aux_bytes\": " << summary.vee_aux_bytes << ",\n"
                << "  \"imag_final_energy\": " << summary.imag_energy << ",\n"
                << "  \"imag_wall_ms\": " << summary.imag_wall_ms << ",\n"
                << "  \"gs_s_lin\": " << summary.m_gs.s_lin << ",\n"
                << "  \"gs_s_vn\": " << summary.gs_s_vn << ",\n"
                << "  \"real_steps\": " << summary.res.real_steps << ",\n"
                << "  \"completed_steps\": " << summary.res.completed_steps << ",\n"
                << "  \"real_wall_ms\": " << summary.res.real_wall_ms << ",\n"
                << "  \"wall_vee_ms\": " << summary.res.wall_vee_ms << ",\n"
                << "  \"wall_dipole_ms\": " << summary.res.wall_dipole_ms << ",\n"
                << "  \"wall_r1_ms\": " << summary.res.wall_r1_ms << ",\n"
                << "  \"wall_r2_ms\": " << summary.res.wall_r2_ms << ",\n"
                << "  \"wall_transpose_ms\": " << summary.res.wall_transpose_ms << ",\n"
                << "  \"final_norm\": " << summary.res.final_norm << ",\n"
                << "  \"final_energy\": " << summary.res.final_energy << ",\n"
                << "  \"final_exch_residual\": " << summary.res.final_exch_residual << ",\n"
                << "  \"max_unitarity_drift\": " << summary.res.max_unitarity_drift << ",\n"
                << "  \"final_s_lin\": " << summary.res.final_s_lin << ",\n"
                << "  \"final_s_vn\": " << summary.res.final_s_vn << ",\n"
                << "  \"final_p_bb\": " << summary.res.final_p_bb << ",\n"
                << "  \"final_p_bi\": " << summary.res.final_p_bi << ",\n"
                << "  \"final_p_ii\": " << summary.res.final_p_ii << "\n"
                << "}\n";
    }
  } catch (const std::exception& e) {
    if (world_comm.rank == 0) std::cerr << "ERROR: " << e.what() << "\n";
#ifdef USE_MPI
    MPI_Finalize();
#endif
    return 1;
  }

#ifdef USE_MPI
  MPI_Finalize();
#endif
  return 0;
}
