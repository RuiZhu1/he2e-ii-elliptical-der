#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PARENT="$(dirname "$ROOT")"
NAME="$(basename "$ROOT")"

mkdir -p "${ROOT}/dist"
OUT="${ROOT}/dist/he2e-elliptical-upload.tar.gz"

tar -czf "$OUT" -C "$PARENT" \
  --exclude="${NAME}/bin/*" \
  --exclude="${NAME}/dist/*" \
  --exclude="${NAME}/results/*" \
  --exclude="${NAME}/figures/*" \
  --exclude="${NAME}/lineshine_logs/*" \
  --exclude="${NAME}/.git" \
  --exclude="*/__pycache__" \
  "$NAME"

echo "[pack] Ready for Shenzhen LineShine upload:"
ls -lh "$OUT"
