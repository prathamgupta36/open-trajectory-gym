#!/usr/bin/env bash
# install_cuda_and_otg.sh
# Usage: ./install_cuda_and_otg.sh
# Run on cluster as the target user. The script will attempt the fallback automatically if the installer fails.

set -euo pipefail

# === Config ===
CUDA_ROOT=/scratch/pnolast9/cuda-12.8
CUDA_DL=/scratch/pnolast9/downloads/cuda
CUDA_TMP=/scratch/pnolast9/tmp/cuda-installer
CUDA_RUNFILE_URL="https://developer.download.nvidia.com/compute/cuda/12.8.0/local_installers/cuda_12.8.0_570.86.10_linux.run"
CUDA_RUNFILE_NAME="cuda_12.8.0_570.86.10_linux.run"
# expected MD5 (from your snippet)
CUDA_RUNFILE_MD5="c71027cf1a4ce84f80b9cbf81116e767"

# Optional: path to the python virtualenv used later
OTG_VENV=/scratch/pnolast9/venvs/otg311
OTG_SRC=/scratch/pnolast9/src/open-trajectory-gym

# Jobs for builds
MAX_JOBS=8

# === Prepare directories ===
mkdir -p "$CUDA_ROOT" "$CUDA_DL" "$CUDA_TMP"
cd "$CUDA_DL"

# === Download runfile (resume if partial) ===
if [ -f "$CUDA_RUNFILE_NAME" ]; then
  echo "Installer already exists: $CUDA_RUNFILE_NAME"
else
  echo "Downloading $CUDA_RUNFILE_NAME to $CUDA_DL ..."
  wget -c "$CUDA_RUNFILE_URL" -O "$CUDA_RUNFILE_NAME"
fi

# === Verify checksum ===
echo "${CUDA_RUNFILE_MD5}  ${CUDA_RUNFILE_NAME}" | md5sum -c -
echo "MD5 verified."

# Make installer executable
chmod +x "$CUDA_RUNFILE_NAME"

# === Run installer (first attempt) ===
INSTALL_LOG="$CUDA_DL/cuda_install.log"
rm -f "$INSTALL_LOG"

echo "Starting CUDA toolkit install (first attempt) ..."
if sh "$CUDA_RUNFILE_NAME" \
    --silent \
    --toolkit \
    --toolkitpath="$CUDA_ROOT" \
    --tmpdir="$CUDA_TMP" \
    --override \
    >"$INSTALL_LOG" 2>&1
then
  echo "CUDA installer succeeded (first attempt)."
else
  echo "CUDA installer failed on first attempt. See $INSTALL_LOG for details."
  echo "Attempting fallback installation with --defaultroot ..."
  # fallback attempt
  set +e
  rm -rf "${CUDA_ROOT}.root" || true
  mkdir -p "${CUDA_ROOT}.root"

  if sh "$CUDA_RUNFILE_NAME" \
      --silent \
      --toolkit \
      --toolkitpath="$CUDA_ROOT" \
      --defaultroot="${CUDA_ROOT}.root" \
      --tmpdir="$CUDA_TMP" \
      --override \
      >>"$INSTALL_LOG" 2>&1
  then
    echo "CUDA installer succeeded using fallback (--defaultroot)."
    set -e
  else
    echo "Fallback installer attempt failed. Tail of log ($INSTALL_LOG):"
    tail -n 200 "$INSTALL_LOG" || true
    echo "Aborting."
    exit 1
  fi
fi

# === Activate env vars for this session ===
export CUDA_HOME="$CUDA_ROOT"
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:$CUDA_HOME/extras/CUPTI/lib64:${LD_LIBRARY_PATH:-}"
export TORCH_CUDA_ARCH_LIST=8.0

echo "nvcc version:"
nvcc --version || echo "nvcc not found in PATH (check $CUDA_HOME/bin)."

# === Python probe (no indentation in heredoc) ===
python - <<'PY'
import sys
try:
    import torch
except Exception as e:
    print("Failed to import torch:", e, file=sys.stderr)
    raise SystemExit(1)
from torch.utils.cpp_extension import CUDA_HOME as TORCH_CUDA_HOME
print("torch:", torch.__version__)
# torch.version.cuda may be None for some builds
print("torch cuda:", getattr(torch.version, "cuda", None))
print("CUDA_HOME (from torch.utils.cpp_extension):", TORCH_CUDA_HOME)
print("cuda available:", torch.cuda.is_available())
if torch.cuda.is_available():
    try:
        print("gpu0:", torch.cuda.get_device_name(0))
    except Exception as e:
        print("Could not get GPU name:", e)
PY

# === OTG RL kernels build/install ===
if [ -d "$OTG_SRC" ]; then
  echo "Preparing OTG RL kernels in $OTG_SRC"
  # Activate venv if it exists
  if [ -f "${OTG_VENV}/bin/activate" ]; then
    # shellcheck disable=SC1090
    source "${OTG_VENV}/bin/activate"
    echo "Activated venv: $OTG_VENV"
  else
    echo "Warning: venv activate not found at ${OTG_VENV}/bin/activate - skipping venv activation"
  fi

  cd "$OTG_SRC"

  export CUDA_HOME="/scratch/pnolast9/cuda-12.8"
  export PATH="$CUDA_HOME/bin:$PATH"
  export LD_LIBRARY_PATH="$CUDA_HOME/lib64:$CUDA_HOME/extras/CUPTI/lib64:${LD_LIBRARY_PATH:-}"
  export TORCH_CUDA_ARCH_LIST=8.0
  export MAX_JOBS=${MAX_JOBS:-8}

  echo "Installing flash-linear-attention and causal-conv1d (no deps)..."
  # If you normally use a wrapper (uv), replace the command accordingly. Here we call pip directly.
  pip install --no-deps flash-linear-attention==0.4.1 causal-conv1d==1.6.0 || {
    echo "pip install failed. If build errors mention unsupported host compiler, retry with:"
    echo "  export NVCC_PREPEND_FLAGS='--allow-unsupported-compiler'"
    echo "Then re-run the pip install command above."
    exit 1
  }

  echo "OTG RL kernel installs completed."
else
  echo "OTG source directory $OTG_SRC not found. Skipping OTG build/install steps."
fi

echo "All done. If you need these environment variables in your shell persistently, add the following to your ~/.bashrc or job script:"
cat <<'EOF'
export CUDA_HOME=/scratch/pnolast9/cuda-12.8
export PATH=$CUDA_HOME/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$CUDA_HOME/extras/CUPTI/lib64:${LD_LIBRARY_PATH:-}
export TORCH_CUDA_ARCH_LIST=8.0
EOF

echo "If pip builds fail with host compiler compatibility issues, run:"
echo "  export NVCC_PREPEND_FLAGS='--allow-unsupported-compiler'"
echo "and retry the pip install that failed."
