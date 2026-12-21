#!/usr/bin/env bash
#DSUB --mpi hmpi
#DSUB -q q_hpcapp
#DSUB -n ls-6dhe-scan
#DSUB -nn 4
#DSUB -rpn 16
#DSUB -R "cpu=37;mem=16G"
#DSUB -oo lineshine_logs/6dhe_scan.%A.out
#DSUB -eo lineshine_logs/6dhe_scan.%A.err
#
# 4-Node (2,304 Compute Cores) Full 6D Elliptical 3D+3D Helium Discovery Campaign:
#   - Physics: 400 nm (omega=0.11390838), I=0.90e15 W/cm^2 (E0=0.160141), 8 cycles sin^2, dt=0.010 (44,128 steps)
#   - Basis:   lmax=3, Lmax=4, Mmax=4 -> 112 full 6D channels (exact z-parity), Nr=448 (dr=0.16, r_max=71.68 a.u.) -> 22.5M unk
#   - Shared L=0, M=0 ground-state checkpoint computed ONCE (<15s) and reused across all ellipticities!
#   - Safe resume: skips any eps whose .json and .csv already exist and are non-empty.
#   - Optional batching to run 2 jobs in parallel:
#       EPS_LIST="0.00 0.05 0.10 0.15 0.20 0.25" dsub -s scripts/lineshine_donau_6d_he_ellip_scan_4n.sh
#       EPS_LIST="0.30 0.35 0.40 0.45 0.50"      dsub -s scripts/lineshine_donau_6d_he_ellip_scan_4n.sh

set -euo pipefail

HPCKIT_ENV="/work_ssd/software/HPCKit/25.2.1/setvars.sh"
if [[ -f "$HPCKIT_ENV" ]]; then
  set +euo pipefail
  # shellcheck disable=SC1090
  source "$HPCKIT_ENV" >/dev/null 2>&1 || source "$HPCKIT_ENV"
  set -euo pipefail
fi

OUT="${OUT_DIR:-results/lineshine_donau/6d_ellip_vel_112ch_I090}"
mkdir -p "$OUT" lineshine_logs

export OMP_NUM_THREADS=36
RANKFILE="$PWD/${CCS_JOB_ID:-local}-rankfile"
RANK=0
for NODE in $(awk '{print $1}' "${CCS_ALLOC_FILE}" | sort -u); do
  for NUMA in {0..15}; do
    echo "rank ${RANK}=${NODE} slot=$((NUMA * 38))-$((NUMA * 38 + 35))"
    RANK=$((RANK + 1))
  done
done > "$RANKFILE"

HMPI_CMD=(
  mpirun
  -x PATH -x LD_LIBRARY_PATH -x OMP_NUM_THREADS
  -x UCX_TLS=sm,rc
  --mca rmaps_rank_file_physical true
  --mca grpcomm_direct_priority 100
  --mca coll_tuned_use_dynamic_rules true
  -x UCX_RNDV_THRESH=512K
  -x OMP_PROC_BIND=close -x OMP_PLACES=cores
  -x BINDPROCNIC_NOSHOW=1
  -x UCX_RC_VERBS_ROCE_LOCAL_SUBNET=y -x UCX_UD_VERBS_ROCE_LOCAL_SUBNET=y
  --mca plm_rsh_agent /usr/bin/ssh
  -np "${RANK}" --rankfile "$RANKFILE"
)

echo "================================================================"
echo "[4N 6D He Elliptical Scan (112ch)] Host=$(hostname) Ranks=${RANK} x 36T = $((RANK * 36))c | JobID=${CCS_JOB_ID:-local}"
echo "================================================================"

GS_FULL="${OUT}/he_gs_L0_lmax3_Nr448_full.ckpt"
GS_VEE0="${OUT}/he_gs_L0_lmax3_Nr448_vee0.ckpt"
GS_K0="${OUT}/he_gs_L0_lmax3_Nr448_kmax0.ckpt"
JOB_TAG="${CCS_JOB_ID:-$$}"

# Step 0: Compute shared L=0, M=0 ground-state checkpoints ONCE (race-free atomic move for parallel jobs!)
if [[ "${RUN_FULL:-1}" == "1" && ! -s "$GS_FULL" ]]; then
  echo "[Step 0a] Computing shared L=0, M=0 Full He ground state (Nr=448, lmax=3)..."
  GS_TMP="${GS_FULL}.tmp.${JOB_TAG}"
  "${HMPI_CMD[@]}" ./bin/qprop2e_ellip_mpi \
    --gauge velocity --Nr 448 --dr 0.16 --Z 2.0 --S 0 --lmax 3 --Lmax 0 --pol-mode ellip_xy \
    --vee-scale 1.0 --imag-steps 1200 --imag-dt 0.005 --gs-only \
    --save-gs-ckpt "$GS_TMP" --threads 36 > "${OUT}/gs_full.${JOB_TAG}.json"
  mv -n "$GS_TMP" "$GS_FULL" 2>/dev/null || true
  rm -f "$GS_TMP"
  grep -E '"imag_final_energy"|"gs_s_vn"|"imag_wall_ms"' "${OUT}/gs_full.${JOB_TAG}.json"
fi

if [[ "${RUN_VEE0_CONTROLS:-0}" == "1" && ! -s "$GS_VEE0" ]]; then
  echo "[Step 0b] Computing shared L=0, M=0 V_ee=0 ground state (Nr=448, lmax=3)..."
  GS_TMP="${GS_VEE0}.tmp.${JOB_TAG}"
  "${HMPI_CMD[@]}" ./bin/qprop2e_ellip_mpi \
    --gauge velocity --Nr 448 --dr 0.16 --Z 2.0 --S 0 --lmax 3 --Lmax 0 --pol-mode ellip_xy \
    --vee-scale 0.0 --imag-steps 1200 --imag-dt 0.005 --gs-only \
    --save-gs-ckpt "$GS_TMP" --threads 36 > "${OUT}/gs_vee0.${JOB_TAG}.json"
  mv -n "$GS_TMP" "$GS_VEE0" 2>/dev/null || true
  rm -f "$GS_TMP"
  grep -E '"imag_final_energy"|"gs_s_vn"|"imag_wall_ms"' "${OUT}/gs_vee0.${JOB_TAG}.json"
fi

if [[ "${RUN_KMAX0_CONTROLS:-0}" == "1" && ! -s "$GS_K0" ]]; then
  echo "[Step 0c] Computing shared L=0, M=0 K_max=0 ground state (Nr=448, lmax=3)..."
  GS_TMP="${GS_K0}.tmp.${JOB_TAG}"
  "${HMPI_CMD[@]}" ./bin/qprop2e_ellip_mpi \
    --gauge velocity --Nr 448 --dr 0.16 --Z 2.0 --S 0 --lmax 3 --Lmax 0 --Kmax 0 --pol-mode ellip_xy \
    --vee-scale 1.0 --imag-steps 1200 --imag-dt 0.005 --gs-only \
    --save-gs-ckpt "$GS_TMP" --threads 36 > "${OUT}/gs_kmax0.${JOB_TAG}.json"
  mv -n "$GS_TMP" "$GS_K0" 2>/dev/null || true
  rm -f "$GS_TMP"
  grep -E '"imag_final_energy"|"gs_s_vn"|"imag_wall_ms"' "${OUT}/gs_kmax0.${JOB_TAG}.json"
fi

COMMON_6D=(
  ./bin/qprop2e_ellip_mpi --gauge velocity --Nr 448 --dr 0.16 --Z 2.0 --S 0 --lmax 3 --Lmax 4 --Mmax 4
  --pol-mode ellip_xy --imag-width 28.0 --imag-vmax 6.0 --imag-order 4
  --pulse sin2 --omega 0.11390838 --E0 0.160141 --cycles 8 --dt 0.010
  --radial-mode sym_1trans --core-radius 10.0 --schmidt-k 16
  --sample-every 4 --ent-every 200 --vn-every 400 --threads 36
)

EPS_LIST="${EPS_LIST:-0.00 0.05 0.10 0.15 0.20 0.25 0.30 0.35 0.40 0.45 0.50}"
if [[ "${RUN_FULL:-1}" == "1" ]]; then
  echo "[Step 1] Full Correlated 6D Velocity-Gauge He Ellipticity Sweep: EPS_LIST=${EPS_LIST}"
  for EPS in $EPS_LIST; do
    TAG="${EPS/./}"
    JOUT="${OUT}/he6d_vel_112ch_I090_full_eps${TAG}.json"
    COUT="${OUT}/he6d_vel_112ch_I090_full_eps${TAG}.csv"
    if [[ -s "$JOUT" && -s "$COUT" ]]; then
      echo "  [eps=${EPS}] Already completed; skipping."
      continue
    fi
    echo "  [eps=${EPS}] Running Full 6D Velocity-Gauge He (112ch, 22.5M unk)..."
    "${HMPI_CMD[@]}" "${COMMON_6D[@]}" --vee-scale 1.0 --ellipticity "${EPS}" \
      --load-ckpt "$GS_FULL" --trace-csv "$COUT" > "$JOUT"
    grep -E '"gauge"|"ellipticity"|"real_wall_ms"|"final_norm"|"final_s_vn"|"final_p_ii"|"final_exch_residual"' "$JOUT"
  done
fi

# Step 2 (opt-in): Uncorrelated V_ee=0 Controls
if [[ "${RUN_VEE0_CONTROLS:-0}" == "1" ]]; then
  echo "[Step 2] Uncorrelated V_ee=0 6D Velocity-Gauge Controls..."
  for EPS in ${VEE0_EPS_LIST:-0.00 0.20 0.40}; do
    TAG="${EPS/./}"
    JOUT="${OUT}/he6d_vel_112ch_I090_vee0_eps${TAG}.json"
    COUT="${OUT}/he6d_vel_112ch_I090_vee0_eps${TAG}.csv"
    if [[ -s "$JOUT" && -s "$COUT" ]]; then
      echo "  [V_ee=0 eps=${EPS}] Already completed; skipping."
      continue
    fi
    "${HMPI_CMD[@]}" "${COMMON_6D[@]}" --vee-scale 0.0 --ellipticity "${EPS}" \
      --load-ckpt "$GS_VEE0" --trace-csv "$COUT" > "$JOUT"
    grep -E '"gauge"|"ellipticity"|"real_wall_ms"|"final_norm"|"final_s_vn"' "$JOUT"
  done
fi

# Step 2b (opt-in): Monopole-only K_max=0 6D Lateral-Repulsion Dissection
if [[ "${RUN_KMAX0_CONTROLS:-0}" == "1" ]]; then
  echo "[Step 2b] Monopole-Only K_max=0 6D Velocity-Gauge Controls..."
  for EPS in ${K0_EPS_LIST:-0.00 0.20 0.30}; do
    TAG="${EPS/./}"
    JOUT="${OUT}/he6d_vel_112ch_I090_kmax0_eps${TAG}.json"
    COUT="${OUT}/he6d_vel_112ch_I090_kmax0_eps${TAG}.csv"
    if [[ -s "$JOUT" && -s "$COUT" ]]; then
      echo "  [K_max=0 eps=${EPS}] Already completed; skipping."
      continue
    fi
    "${HMPI_CMD[@]}" "${COMMON_6D[@]}" --Kmax 0 --vee-scale 1.0 --ellipticity "${EPS}" \
      --load-ckpt "$GS_K0" --trace-csv "$COUT" > "$JOUT"
    grep -E '"gauge"|"ellipticity"|"real_wall_ms"|"final_norm"|"final_s_vn"|"final_p_ii"' "$JOUT"
  done
fi

# Step 3 (disabled by default on multi-node jobs so 1,100+ cores never sit idle!)
if [[ "${RUN_1E_BENCH:-0}" == "1" ]]; then
  echo "[Step 3] Matching 3D Tong-Lin SAE He Benchmark on identical Nr=448, dr=0.16 grid..."
  for EPS in $EPS_LIST; do
    TAG="${EPS/./}"
    JOUT="${OUT}/he1e_sae_I090_eps${TAG}.json"
    COUT="${OUT}/he1e_sae_I090_eps${TAG}.csv"
    if [[ -s "$JOUT" && -s "$COUT" ]]; then continue; fi
    ./bin/qprop1e --dim 44 --backend parity_split --even-z-parity --he-sae --Nr 448 --dr 0.16 --L 32 \
      --imag-width 28.0 --imag-vmax 6.0 --imag-order 4 \
      --pulse sin2_ellip --omega 0.11390838 --E0 0.160141 --ellipticity "${EPS}" --cycles 8 \
      --dt 0.010 --imag-steps 1000 --imag-dt 0.010 \
      --sample-every 4 --threads 36 --trace-csv "$COUT" > "$JOUT"
  done
fi

echo "[4N 6D He Elliptical Scan] Complete at $(date)."
