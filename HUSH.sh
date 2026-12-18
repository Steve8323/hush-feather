#!/usr/bin/env bash
set -euo pipefail
base="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export PYTORCH_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
unset PYTHONOPTIMIZE
action=${1:-}
shift || true
case "$action" in
  prepare) exec python3 -EB "$base/prepare_usr.py" "$@" ;;
  video) exec python3 -EB "$base/prepare_video.py" "$@" ;;
  read) exec python3 -EB "$base/work/compact/feather_cli.py" "$@" ;;
  verify) exec python3 -ESB "$base/verify.py" "$@" ;;
  *) echo "Use HUSH.sh prepare CHECKPOINT | video INPUT OUTPUT --assets DIR | read CROPS.npz | verify [--model]" >&2; exit 2 ;;
esac
