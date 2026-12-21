#!/usr/bin/env bash
#DSUB --mpi hmpi
#DSUB -q q_hpcapp
#DSUB -n ls-vel-52dt005
#DSUB -nn 2
#DSUB -rpn 16
#DSUB -R "cpu=37;mem=16G"
#DSUB -oo lineshine_logs/vel_52dt005.%A.out
#DSUB -eo lineshine_logs/vel_52dt005.%A.err
#
# 2-Node (1,152 Compute Cores) Cross-Gauge & Nyquist-Free lmax=4 Verification:
#   Runs 52ch (lmax=4, Lmax=6, Nr=512, dr=0.16) in Velocity Gauge with dt=0.005
#   (dt * omega_cent(l=4, r=dr) = 0.005 * 390.6 = 1.95 < pi -> zero small-r aliasing!),
#   directly verifying gauge equivalence with Paper 1's Length-Gauge 52ch DER plateau.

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
echo "[2N Velocity-Gauge 52ch dt=0.005 Proof] Host=$(hostname) Ranks=${RANK} x 36T = $((RANK * 36))c | JobID=${CCS_JOB_ID:-local}"
echo "================================================================"

"${HMPI_CMD[@]}" ./bin/qprop2e_ellip_mpi --gauge velocity --pol-mode linear_z \
  --Nr 512 --dr 0.16 --Z 2.0 --S 0 --lmax 4 --Lmax 6 --Kmax 8 --vee-scale 1.0 \
  --imag-width 28.0 --imag-vmax 6.0 --imag-order 4 \
  --pulse sin2 --omega 0.1139083788875 --E0 0.160000 --cycles 8 --dt 0.005 \
  --imag-steps 1200 --imag-dt 0.005 \
  --radial-mode sym_1trans --core-radius 10.0 --schmidt-k 16 \
  --sample-every 8 --ent-every 400 --vn-every 800 --threads 36 \
  --trace-csv "${OUT}/he3d_vel_52ch_Nr512_dt005_I090.csv" > "${OUT}/he3d_vel_52ch_Nr512_dt005_I090.json"

grep -E '"n_chan"|"imag_final_energy"|"real_wall_ms"|"final_norm"|"final_s_vn"|"final_exch_residual"' \
  "${OUT}/he3d_vel_52ch_Nr512_dt005_I090.json"

echo "[2N Velocity-Gauge 52ch dt=0.005 Proof] Complete at $(date)."
