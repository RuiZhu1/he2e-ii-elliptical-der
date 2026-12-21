#!/usr/bin/env bash
#DSUB --mpi hmpi
#DSUB -q q_hpcapp
#DSUB -n ls-vel-verdict
#DSUB -nn 4
#DSUB -rpn 16
#DSUB -R "cpu=37;mem=16G"
#DSUB -oo lineshine_logs/vel_verdict.%A.out
#DSUB -eo lineshine_logs/vel_verdict.%A.err
#
# 4-Node (2,304 Compute Cores) Cross-Gauge & Angular Convergence Verdict at eps=0 (LINEAR_Z):
#   Directly matches Paper 1's exact Nr=512, dr=0.16, E0=0.160000 grid in VELOCITY GAUGE across:
#     [1/3] 25ch (lmax=3, Lmax=4, Nr=512) -> isolates Nr=448 vs 512 from lmax=3 vs 4
#     [2/3] 52ch (lmax=4, Lmax=6, Nr=512) -> exact Paper 1 52ch grid in Velocity Gauge
#     [3/3] 88ch (lmax=5, Lmax=8, Nr=512) -> exact Paper 1 88ch grid in Velocity Gauge
#   Est. total wall time: ~25-35 min (~1,000 core-hours).

set -euo pipefail

HPCKIT_ENV="/work_ssd/software/HPCKit/25.2.1/setvars.sh"
if [[ -f "$HPCKIT_ENV" ]]; then
  set +euo pipefail
  # shellcheck disable=SC1090
  source "$HPCKIT_ENV" >/dev/null 2>&1 || source "$HPCKIT_ENV"
  set -euo pipefail
fi

OUT="results/lineshine_donau/6d_vel_verdict_linz"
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
echo "[4N Velocity-Gauge Cross-Gauge Verdict (LINEAR_Z)] Host=$(hostname) Ranks=${RANK} x 36T = $((RANK * 36))c | JobID=${CCS_JOB_ID:-local}"
echo "================================================================"

COMMON_LIN=(
  ./bin/qprop2e_ellip_mpi --gauge velocity --pol-mode linear_z
  --Nr 512 --dr 0.16 --Z 2.0 --S 0 --vee-scale 1.0
  --imag-width 28.0 --imag-vmax 6.0 --imag-order 4
  --pulse sin2 --omega 0.1139083788875 --E0 0.160000 --cycles 8 --dt 0.010
  --imag-steps 1200 --imag-dt 0.005
  --radial-mode sym_1trans --core-radius 10.0 --schmidt-k 16
  --sample-every 4 --ent-every 200 --vn-every 400 --threads 36
)

echo "[1/3] Velocity-Gauge LINEAR_Z 25ch (lmax=3, Lmax=4, Nr=512)..."
"${HMPI_CMD[@]}" "${COMMON_LIN[@]}" --lmax 3 --Lmax 4 --Kmax 6 \
  --trace-csv "${OUT}/he3d_vel_25ch_Nr512_I090.csv" > "${OUT}/he3d_vel_25ch_Nr512_I090.json"
grep -E '"n_chan"|"imag_final_energy"|"real_wall_ms"|"final_norm"|"final_s_vn"|"final_exch_residual"' "${OUT}/he3d_vel_25ch_Nr512_I090.json"

echo "[2/3] Velocity-Gauge LINEAR_Z 52ch (lmax=4, Lmax=6, Nr=512 — exact Paper 1 52ch grid)..."
"${HMPI_CMD[@]}" "${COMMON_LIN[@]}" --lmax 4 --Lmax 6 --Kmax 8 \
  --trace-csv "${OUT}/he3d_vel_52ch_Nr512_I090.csv" > "${OUT}/he3d_vel_52ch_Nr512_I090.json"
grep -E '"n_chan"|"imag_final_energy"|"real_wall_ms"|"final_norm"|"final_s_vn"|"final_exch_residual"' "${OUT}/he3d_vel_52ch_Nr512_I090.json"

echo "[3/3] Velocity-Gauge LINEAR_Z 88ch (lmax=5, Lmax=8, Nr=512 — exact Paper 1 88ch grid)..."
"${HMPI_CMD[@]}" "${COMMON_LIN[@]}" --lmax 5 --Lmax 8 --Kmax 10 \
  --trace-csv "${OUT}/he3d_vel_88ch_Nr512_I090.csv" > "${OUT}/he3d_vel_88ch_Nr512_I090.json"
grep -E '"n_chan"|"imag_final_energy"|"real_wall_ms"|"final_norm"|"final_s_vn"|"final_exch_residual"' "${OUT}/he3d_vel_88ch_Nr512_I090.json"

echo "[4N Velocity-Gauge Verdict] Complete at $(date)."
