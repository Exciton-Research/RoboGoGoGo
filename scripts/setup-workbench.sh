#!/usr/bin/env bash
# Backend and model dependencies stay in separate repository-local environments.
set -euo pipefail
workbench_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$workbench_root"
workbench_models=false
workbench_cpu=false
workbench_dev=false
for workbench_arg in "$@"; do
  case "$workbench_arg" in
    --models) workbench_models=true ;;
    --cpu) workbench_cpu=true ;;
    --dev) workbench_dev=true ;;
    --help|-h)
      echo "Usage: PYTHON=python3.12 bash scripts/setup-workbench.sh [--models] [--cpu] [--dev]"
      echo "Creates .venv-workbench; --models also creates .venv-lerobot."
      echo "--cpu selects CPU PyTorch on Linux; no system packages or model weights are installed."
      exit 0 ;;
    *) echo "Unknown option: $workbench_arg" >&2; exit 2 ;;
  esac
done
workbench_python="${PYTHON:-python3}"
"$workbench_python" -c 'import sys; assert sys.version_info >= (3,12), "Workbench setup requires Python 3.12+"'
mkdir -p runs/workbench/tmp runs/workbench/pip-cache
export TMPDIR="$workbench_root/runs/workbench/tmp"
export PIP_CACHE_DIR="$workbench_root/runs/workbench/pip-cache"
workbench_sim_env="${ROBOGOGOGO_WORKBENCH_VENV:-$workbench_root/.venv-workbench}"
workbench_model_env="${ROBOGOGOGO_MODEL_VENV:-$workbench_root/.venv-lerobot}"
if [[ "$workbench_sim_env" == "$workbench_model_env" ]]; then
  echo "Simulator and model virtual environments must be different." >&2; exit 2
fi
if [[ ! -d "$workbench_sim_env" ]]; then "$workbench_python" -m venv "$workbench_sim_env"; fi
workbench_extras="workbench"
if "$workbench_dev"; then workbench_extras="workbench,dev"; fi
"$workbench_sim_env/bin/python" -m pip install -e ".[$workbench_extras]"
if "$workbench_models"; then
  if [[ ! -d "$workbench_model_env" ]]; then "$workbench_python" -m venv "$workbench_model_env"; fi
  if "$workbench_cpu" && [[ "$(uname -s)" == Linux ]]; then
    "$workbench_model_env/bin/python" -m pip install 'torch>=2.7,<2.16' 'torchvision>=0.22,<0.30' \
      --index-url https://download.pytorch.org/whl/cpu
  fi
  workbench_model_extras="lerobot"
  if "$workbench_dev"; then workbench_model_extras="lerobot,dev"; fi
  "$workbench_model_env/bin/python" -m pip install -e ".[$workbench_model_extras]"
fi
"$workbench_sim_env/bin/robogogogo-workbench" backends
echo "Ready. Run $workbench_sim_env/bin/robogogogo-workbench --help"
