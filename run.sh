#!/usr/bin/env bash
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
cd "$root"
usage() {
  cat <<'HELP'
bash run.sh setup
bash run.sh smoke [module:Policy] [--policy-kwargs JSON] [--renderer-device DEVICE]
bash run.sh eval-60 module:Policy [--policy-kwargs JSON] [--renderer-device DEVICE]
bash run.sh eval module:Policy [--policy-kwargs JSON] [--renderer-device DEVICE]
bash run.sh score DIRECTORY
HELP
}
mode="${1:-help}"
shift || true
py="${SIMPLER_PYTHON:-$root/.venv/bin/python}"
export MS2_REAL2SIM_ASSET_DIR="${MS2_REAL2SIM_ASSET_DIR:-$root/ManiSkill2_real2sim/data}"
export PYTHONPATH="$root:$root/ManiSkill2_real2sim:${PYTHONPATH:-}"
case "$mode" in
  help|--help|-h) usage; exit 0 ;;
  setup)
    if [[ -n "${SIMPLER_PYTHON:-}" && "$SIMPLER_PYTHON" != "$root/.venv/bin/python" ]]; then
      echo 'Setup creates .venv. Unset SIMPLER_PYTHON, or use your prepared environment directly.' >&2
      exit 2
    fi
    if [[ ! -x "$py" ]]; then python3.10 -m venv .venv; fi
    "$py" -m pip install --upgrade 'pip<26' 'setuptools<81' wheel
    "$py" -m pip install 'numpy<2' 'opencv-python<4.12' 'ipython<9' matplotlib -e ./ManiSkill2_real2sim
    "$py" -m pip install -e . --no-deps
    "$py" -m pip check
    "$py" scripts/prepare_assets.py "$MS2_REAL2SIM_ASSET_DIR"
    "$py" scripts/eval_simplerenv_spatial.py --help > /dev/null
    echo 'Ready. Run bash run.sh smoke'
    exit 0 ;;
  score)
    [[ $# == 1 && -d "$1" ]] || { usage >&2; exit 2; }
    exec python3 scripts/score_simplerenv_spatial.py "$1" --json "$1/summary.json" ;;
  smoke|eval-60|eval) ;;
  *) usage >&2; exit 2 ;;
esac

[[ -x "$py" ]] || { echo 'Run bash run.sh setup or set SIMPLER_PYTHON.' >&2; exit 1; }
if [[ "$mode" == smoke && ( $# == 0 || "$1" == --* ) ]]; then
  set -- examples.zero_policy:ZeroPolicy "$@"
fi
[[ $# -gt 0 && "$1" == *:* ]] || { usage >&2; exit 2; }
policy="$1"
shift
options=()
while (( $# )); do
  case "$1" in
    --policy-kwargs|--renderer-device) options+=("$1" "${2:?Missing value}"); shift 2 ;;
    *) usage >&2; exit 2 ;;
  esac
done

"$py" scripts/prepare_assets.py "$MS2_REAL2SIM_ASSET_DIR"
mkdir -p results
run=$(mktemp -d "$root/results/$mode-XXXXXXXX")
echo "Run directory: $run"
seeds=(20260810 20260922 20261022)
score_flags=()
case "$mode" in
  smoke) seeds=(20260810); options+=(--max-episodes 1 --max-steps 2) ;;
  eval-60) options+=(--max-episodes 1); score_flags=(--allow-incomplete) ;;
esac
for seed in "${seeds[@]}"; do
  "$py" -u scripts/eval_simplerenv_spatial.py \
    --config "configs/simplerenv_spatial/google20_seed$seed.yaml" \
    --out-dir "$run/seed-$seed" --policy "$policy" "${options[@]}" \
    2>&1 | tee "$run/seed-$seed.log"
done
if [[ "$mode" == smoke ]]; then
  "$py" - "$run" <<'CHECK'
import json
import sys
from pathlib import Path
reports = [json.loads(p.read_text()) for p in Path(sys.argv[1]).glob("seed-*/*_aggregate.json")]
if len(reports) != 20 or len({r["config"]["subname"] for r in reports}) != 20:
    sys.exit("Expected reports for 20 distinct tasks.")
for report in reports:
    episodes = [e for task in report["tasks"] for e in task["episodes"]]
    if len(episodes) != 1 or episodes[0].get("failure_reason") or not 1 <= episodes[0]["steps"] <= 2:
        sys.exit(f"Check {report['config']['subname']} for rollout errors.")
print("20 tasks checked.")
CHECK
else
  "$py" scripts/score_simplerenv_spatial.py "$run" "${score_flags[@]}" --json "$run/summary.json"
  echo "Scores: $run/summary.json"
fi
