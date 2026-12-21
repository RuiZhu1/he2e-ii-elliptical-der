#!/usr/bin/env bash
#DSUB --mpi hmpi
#DSUB -q q_hpcapp
#DSUB -n ls-6dhe-293ch
#DSUB -nn 8
#DSUB -rpn 16
#DSUB -R "cpu=37;mem=16G"
#DSUB -oo lineshine_logs/6dhe_293ch.%A.out
#DSUB -eo lineshine_logs/6dhe_293ch.%A.err
#
# 8-Node (4,608 Compute Cores — fits inside default 6,080-core public limit!)
# Full Converged 293-Channel 6D Elliptical 3D+3D Helium Production & Convergence Sweep:
#   - Basis: lmax=4, Lmax=6, Mmax=6 -> 293 full 6D channels (exact z-parity), Nr=448 -> 58.8M complex unknowns (0.94 GB!)
#   - Also directly tests K_max=0 (monopole-only radial screening) vs Full K_max=8 under elliptical polarization!
#   - Override nodes up to 16N-32N once the 40,000-core formal contract activates!

set -euo pipefail

HPCKIT_ENV="/work_ssd/software/HPCKit/25.2.1/setvars.sh"
if [[ -f "$HPCKIT_ENV" ]]; then
  set +euo pipefail
  # shellcheck disable=SC1090
  source "$HPCKIT_ENV" >/dev/null 2>&1 || source "$HPCKIT_ENV"
  set -euo pipefail
fi

OUT="${OUT_DIR:-results/lineshine_donau/6d_ellip_vel_293ch_I090}"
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
echo "[8N 293ch Full 6D He Elliptical] Host=$(hostname) Ranks=${RANK} x 36T = $((RANK * 36))c | JobID=${CCS_JOB_ID:-local}"
echo "================================================================"

GS_FULL="${OUT}/he_gs_L0_lmax4_Nr448_full.ckpt"
GS_K0="${OUT}/he_gs_L0_lmax4_Nr448_kmax0.ckpt"
JOB_TAG="${CCS_JOB_ID:-$$}"

if [[ ! -s "$GS_FULL" ]]; then
  echo "[Step 0a] Computing shared L=0, M=0 Full He ground state (lmax=4, Nr=448)..."
  GS_TMP="${GS_FULL}.tmp.${JOB_TAG}"
  "${HMPI_CMD[@]}" ./bin/qprop2e_ellip_mpi \
    --gauge velocity --Nr 448 --dr 0.16 --Z 2.0 --S 0 --lmax 4 --Lmax 0 --Kmax 8 --pol-mode ellip_xy \
    --vee-scale 1.0 --imag-steps 1200 --imag-dt 0.005 --gs-only \
    --save-gs-ckpt "$GS_TMP" --threads 36 > "${OUT}/gs_293_full.${JOB_TAG}.json"
  mv -n "$GS_TMP" "$GS_FULL" 2>/dev/null || true
  rm -f "$GS_TMP"
  grep -E '"imag_final_energy"|"gs_s_vn"' "${OUT}/gs_293_full.${JOB_TAG}.json"
fi

if [[ "${RUN_KMAX0:-0}" == "1" && ! -s "$GS_K0" ]]; then
  echo "[Step 0b] Computing shared L=0, M=0 K_max=0 ground state (lmax=4, Nr=448)..."
  GS_TMP="${GS_K0}.tmp.${JOB_TAG}"
  "${HMPI_CMD[@]}" ./bin/qprop2e_ellip_mpi \
    --gauge velocity --Nr 448 --dr 0.16 --Z 2.0 --S 0 --lmax 4 --Lmax 0 --Kmax 0 --pol-mode ellip_xy \
    --vee-scale 1.0 --imag-steps 1200 --imag-dt 0.005 --gs-only \
    --save-gs-ckpt "$GS_TMP" --threads 36 > "${OUT}/gs_293_kmax0.${JOB_TAG}.json"
  mv -n "$GS_TMP" "$GS_K0" 2>/dev/null || true
  rm -f "$GS_TMP"
  grep -E '"imag_final_energy"|"gs_s_vn"' "${OUT}/gs_293_kmax0.${JOB_TAG}.json"
fi

COMMON_293=(
  ./bin/qprop2e_ellip_mpi --gauge velocity --Nr 448 --dr 0.16 --Z 2.0 --S 0 --lmax 4 --Lmax 6 --Mmax 6
  --pol-mode ellip_xy --imag-width 28.0 --imag-vmax 6.0 --imag-order 4
  --pulse sin2 --omega 0.11390838 --E0 0.160141 --cycles 8 --dt 0.005
  --radial-mode sym_1trans --core-radius 10.0 --schmidt-k 16
  --sample-every 8 --ent-every 500 --vn-every 1000 --threads 36
)

EPS_LIST="${EPS_LIST:-0.00 0.10 0.20 0.30 0.40 0.50}"
echo "[Step 1] Full 293ch 6D Velocity-Gauge He (Kmax=8) Ellipticity Sweep: ${EPS_LIST}"
for EPS in $EPS_LIST; do
  TAG="${EPS/./}"
  JOUT="${OUT}/he6d_vel_293ch_I090_full_eps${TAG}.json"
  COUT="${OUT}/he6d_vel_293ch_I090_full_eps${TAG}.csv"
  if [[ -s "$JOUT" && -s "$COUT" ]]; then
    echo "  [293ch eps=${EPS}] Already completed; skipping."
    continue
  fi
  echo "  [293ch eps=${EPS}] Running 58.8M-unknown 6D Velocity-Gauge He..."
  "${HMPI_CMD[@]}" "${COMMON_293[@]}" --Kmax 8 --vee-scale 1.0 --ellipticity "${EPS}" \
    --load-ckpt "$GS_FULL" --trace-csv "$COUT" > "$JOUT"
  grep -E '"gauge"|"ellipticity"|"real_wall_ms"|"final_norm"|"final_s_vn"|"final_p_ii"|"final_exch_residual"' "$JOUT"
done

# Optional K_max=0 angular-repulsion dissection under elliptical polarization (tests lateral V_ee kick directly!)
if [[ "${RUN_KMAX0:-0}" == "1" ]]; then
  echo "[Step 2] Monopole-Only K_max=0 6D Velocity-Gauge Elliptical Dissection (eps=0.00, 0.20, 0.40)..."
  for EPS in ${K0_EPS_LIST:-0.00 0.20 0.40}; do
    TAG="${EPS/./}"
    JOUT="${OUT}/he6d_vel_293ch_I090_kmax0_eps${TAG}.json"
    COUT="${OUT}/he6d_vel_293ch_I090_kmax0_eps${TAG}.csv"
    if [[ -s "$JOUT" && -s "$COUT" ]]; then continue; fi
    "${HMPI_CMD[@]}" "${COMMON_293[@]}" --Kmax 0 --vee-scale 1.0 --ellipticity "${EPS}" \
      --load-ckpt "$GS_K0" --trace-csv "$COUT" > "$JOUT"
    grep -E '"gauge"|"ellipticity"|"real_wall_ms"|"final_norm"|"final_s_vn"|"final_p_ii"' "$JOUT"
  done
fi

echo "[8N 293ch Full 6D He Elliptical] Complete at $(date)."
