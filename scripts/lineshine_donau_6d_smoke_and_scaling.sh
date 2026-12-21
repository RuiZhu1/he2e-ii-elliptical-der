#!/usr/bin/env bash
#DSUB --mpi hmpi
#DSUB -q q_hpcapp
#DSUB -n ls-6d-smoke
#DSUB -nn 2
#DSUB -rpn 16
#DSUB -R "cpu=37;mem=16G"
#DSUB -oo lineshine_logs/6d_smoke.%A.out
#DSUB -eo lineshine_logs/6d_smoke.%A.err
#
# Live ARMv8+SVE (BiSheng clang++ + HMPI) 6D Elliptical Verification & Scaling Profile
# Override nodes freely: dsub -nn 1/2/4/8 -s scripts/lineshine_donau_6d_smoke_and_scaling.sh

set -euo pipefail

HPCKIT_ENV="/work_ssd/software/HPCKit/25.2.1/setvars.sh"
if [[ -f "$HPCKIT_ENV" ]]; then
  set +euo pipefail
  # shellcheck disable=SC1090
  source "$HPCKIT_ENV" >/dev/null 2>&1 || source "$HPCKIT_ENV"
  set -euo pipefail
fi

OUT="results/lineshine_donau/6d_smoke_vel"
mkdir -p "$OUT" lineshine_logs

export OMP_NUM_THREADS=36
RANKFILE="$PWD/${CCS_JOB_ID:-local}-rankfile"
RANK=0
NODES=0
for NODE in $(awk '{print $1}' "${CCS_ALLOC_FILE}" | sort -u); do
  NODES=$((NODES + 1))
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

CORES=$((RANK * 36))
TAG="${NODES}n_${CORES}c"
echo "================================================================"
echo "[LineShine 6D Ellip Smoke+Scale] Nodes=${NODES} Ranks=${RANK} x 36T = ${CORES}c | JobID=${CCS_JOB_ID:-local}"
echo "================================================================"

echo "[1/3] Live BiSheng ARMv8+SVE 6D Velocity-Gauge SO(3) + Chirality Audit (Nr=64, lmax=2, Lmax=4, 80 steps)..."
"${HMPI_CMD[@]}" ./bin/qprop2e_ellip_mpi \
  --gauge velocity --Nr 64 --dr 0.25 --Z 2.0 --S 0 --lmax 2 --Lmax 4 --pol-mode linear_z \
  --omega 0.45 --E0 0.30 --cycles 1.5 --dt 0.04 --steps 80 \
  --imag-steps 120 --imag-dt 0.02 --sample-every 2 --ent-every 40 --vn-every 80 \
  --threads 36 --trace-csv "${OUT}/audit_${TAG}_linz.csv" > "${OUT}/audit_${TAG}_linz.json"

"${HMPI_CMD[@]}" ./bin/qprop2e_ellip_mpi \
  --gauge velocity --Nr 64 --dr 0.25 --Z 2.0 --S 0 --lmax 2 --Lmax 4 --pol-mode ellip_xy --ellipticity 0.0 \
  --omega 0.45 --E0 0.30 --cycles 1.5 --dt 0.04 --steps 80 \
  --imag-steps 120 --imag-dt 0.02 --sample-every 2 --ent-every 40 --vn-every 80 \
  --threads 36 --trace-csv "${OUT}/audit_${TAG}_xy0.csv" > "${OUT}/audit_${TAG}_xy0.json"

"${HMPI_CMD[@]}" ./bin/qprop2e_ellip_mpi \
  --gauge velocity --Nr 64 --dr 0.25 --Z 2.0 --S 0 --lmax 2 --Lmax 4 --pol-mode ellip_xy --ellipticity 0.35 \
  --omega 0.45 --E0 0.30 --cycles 1.5 --dt 0.04 --steps 80 \
  --imag-steps 120 --imag-dt 0.02 --sample-every 2 --ent-every 40 --vn-every 80 \
  --threads 36 --trace-csv "${OUT}/audit_${TAG}_pos.csv" > "${OUT}/audit_${TAG}_pos.json"

"${HMPI_CMD[@]}" ./bin/qprop2e_ellip_mpi \
  --gauge velocity --Nr 64 --dr 0.25 --Z 2.0 --S 0 --lmax 2 --Lmax 4 --pol-mode ellip_xy --ellipticity -0.35 \
  --omega 0.45 --E0 0.30 --cycles 1.5 --dt 0.04 --steps 80 \
  --imag-steps 120 --imag-dt 0.02 --sample-every 2 --ent-every 40 --vn-every 80 \
  --threads 36 --trace-csv "${OUT}/audit_${TAG}_neg.csv" > "${OUT}/audit_${TAG}_neg.json"

python3 - "${OUT}/audit_${TAG}_linz.csv" "${OUT}/audit_${TAG}_xy0.csv" "${OUT}/audit_${TAG}_pos.csv" "${OUT}/audit_${TAG}_neg.csv" <<'PY'
import csv, sys
def load(p):
    with open(p) as f: return [{k: float(v) for k, v in r.items()} for r in csv.DictReader(f)]
lz, xy0, pos, neg = [load(p) for p in sys.argv[1:5]]
so3_acc = max(abs(a["acc_x"] - b["acc_z"]) for a, b in zip(xy0, lz))
leak_y = max(abs(a["acc_y"]) for a in xy0)
ch_x = max(abs(a["acc_x"] - b["acc_x"]) for a, b in zip(pos, neg))
ch_y = max(abs(a["acc_y"] + b["acc_y"]) for a, b in zip(pos, neg))
print(f"  [LIVE ARMv8+SVE VEL-GAUGE AUDIT] SO(3) max|acc_x-acc_z|={so3_acc:.3e} | eps=0 leak|acc_y|={leak_y:.3e} | chirality (dx,dy)=({ch_x:.3e},{ch_y:.3e})")
assert so3_acc < 1e-11 and leak_y < 1e-12 and ch_x < 1e-12 and ch_y < 1e-12, "LIVE AUDIT FAILED!"
PY

echo "[2/3] 112-channel 6D Velocity-Gauge Discovery Grid Profile (Nr=448, lmax=3, Lmax=4, 22.5M unk, 40 steps, eps=0.25)..."
"${HMPI_CMD[@]}" ./bin/qprop2e_ellip_mpi \
  --gauge velocity --Nr 448 --dr 0.16 --Z 2.0 --S 0 --lmax 3 --Lmax 4 --pol-mode ellip_xy --ellipticity 0.25 \
  --omega 0.11390838 --E0 0.160141 --cycles 8 --dt 0.010 --steps 40 \
  --imag-steps 0 --radial-mode sym_1trans --sample-every 40 --ent-every 0 --vn-every 0 \
  --threads 36 > "${OUT}/prof_${TAG}_112ch_Nr448_vel_1trans.json"
grep -E '"gauge"|"n_chan"|"total_unknowns"|"vee_aux_bytes"|"real_wall_ms"|"wall_vee_ms"|"wall_dipole_ms"|"wall_r1_ms"|"wall_r2_ms"|"wall_transpose_ms"|"final_exch_residual"' \
  "${OUT}/prof_${TAG}_112ch_Nr448_vel_1trans.json"

echo "[3/3] 293-channel 6D Velocity-Gauge Full Converged Grid Profile (Nr=448, lmax=4, Lmax=6, 58.8M unk, 20 steps, eps=0.25)..."
"${HMPI_CMD[@]}" ./bin/qprop2e_ellip_mpi \
  --gauge velocity --Nr 448 --dr 0.16 --Z 2.0 --S 0 --lmax 4 --Lmax 6 --pol-mode ellip_xy --ellipticity 0.25 \
  --omega 0.11390838 --E0 0.160141 --cycles 8 --dt 0.010 --steps 20 \
  --imag-steps 0 --radial-mode sym_1trans --sample-every 20 --ent-every 0 --vn-every 0 \
  --threads 36 > "${OUT}/prof_${TAG}_293ch_Nr448_vel_1trans.json"
grep -E '"gauge"|"n_chan"|"total_unknowns"|"vee_aux_bytes"|"real_wall_ms"|"wall_vee_ms"|"wall_dipole_ms"|"wall_r1_ms"|"wall_r2_ms"|"wall_transpose_ms"|"final_exch_residual"' \
  "${OUT}/prof_${TAG}_293ch_Nr448_vel_1trans.json"

echo "[LineShine 6D Ellip Smoke+Scale] Complete at $(date)."
