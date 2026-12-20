#!/usr/bin/env bash
# Create a local venv, install the project (editable) and check CUDA.
#
#   bash scripts/setup.sh
#
# On a rented GPU box whose driver needs a specific CUDA runtime, pin the wheel:
#   TORCH_INDEX_URL=https://download.pytorch.org/whl/cu124 bash scripts/setup.sh
set -euo pipefail
cd "$(dirname "$0")/.."

PYTHON="${PYTHON:-python3}"
VENV=".venv"
TORCH_VERSION="${TORCH_VERSION:-2.7.1}"

if [ ! -d "$VENV" ]; then
  echo ">> creating venv at $VENV"
  "$PYTHON" -m venv "$VENV"
fi

# shellcheck disable=SC1091
. "$VENV/bin/activate"
python -m pip install --upgrade pip wheel

if [ -n "${TORCH_INDEX_URL:-}" ]; then
  echo ">> installing torch==${TORCH_VERSION} from ${TORCH_INDEX_URL}"
  pip install "torch==${TORCH_VERSION}" --index-url "${TORCH_INDEX_URL}"
  # torch is already satisfied; install the rest of the project without re-resolving it
  pip install -e . --no-build-isolation
else
  pip install -e .
fi

echo
echo ">> CUDA sanity check"
python - <<'PY'
import shutil
import subprocess
import sys

try:
    import torch
except Exception as exc:  # noqa: BLE001
    sys.exit(f"torch import failed: {exc}")

print(f"   torch {torch.__version__} | cuda available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    for i in range(torch.cuda.device_count()):
        print(f"   gpu[{i}]: {torch.cuda.get_device_name(i)}")
else:
    smi = shutil.which("nvidia-smi")
    if smi:
        try:
            out = subprocess.run([smi, "--version"], capture_output=True, text=True).stdout
            print("   nvidia-smi detected, but torch sees no CUDA:")
            for line in out.splitlines():
                if "CUDA Version" in line or "Driver Version" in line:
                    print("     " + line.strip())
            print("   -> install a matching wheel, e.g.:")
            print("      TORCH_INDEX_URL=https://download.pytorch.org/whl/cu124 bash scripts/setup.sh")
        except Exception:  # noqa: BLE001
            pass
    else:
        print("   no NVIDIA driver found -> CPU mode (fine for smoke tests, slow for training)")
PY

echo
echo ">> venv ready: $(python -c 'import sys; print(sys.executable)')"
echo ">> next:"
echo "   export LC_DATASET__ROOT=/path/to/highd-dataset-v1.0"
echo "   python run.py doctor"