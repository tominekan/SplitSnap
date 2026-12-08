#!/usr/bin/env bash
# Set up the environment and run iterations 9-11 (discounts, digits-only re-read, rectification v2):
# development on the validation splits, then the full ablation table on the test splits.
#
#   bash scripts/run_iterations.sh                 # Tesseract rows (the iterations are developed on these)
#   bash scripts/run_iterations.sh --easyocr       # also the EasyOCR rows (installs PyTorch, much slower)
#
# Options:
#   --easyocr               install EasyOCR and add its rows to the test table
#   --workers N             worker processes for Tesseract (default: from CPU count and memory)
#   --easyocr-workers N     worker processes for EasyOCR (default: from CPU count and memory, ~4 GB each)
#   --easyocr-gpu           run EasyOCR on a CUDA GPU (sets SPLITSNAP_EASYOCR_GPU=1)
#   --system-tesseract      use the tesseract on PATH instead of installing 5.5.3 into tools/tess
#   --skip-setup            do not create the venv, install packages, Tesseract or data
#   --skip-tests            do not run the unit tests first
#   --dev-only              stop after the validation step (results/iterations_best.json)
#
# Everything is installed inside the project folder: .venv/, tools/ (Tesseract via micromamba), data/.
# Output: results/logs/run_iterations.txt (this whole run), results/logs/iterations_val.txt (validation),
# results/iterations_best.json (choices), results/summary.md/.csv and results/logs/evaluate.txt (test table).
set -euo pipefail

cd "$(dirname "$0")/.."
ROOT=$PWD
EASYOCR=0; EASY_GPU=0; SYSTEM_TESS=0; SKIP_SETUP=0; SKIP_TESTS=0; DEV_ONLY=0; WORKERS=""; EASY_WORKERS=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --easyocr) EASYOCR=1 ;;
    --easyocr-gpu) EASYOCR=1; EASY_GPU=1 ;;
    --workers) WORKERS=$2; shift ;;
    --easyocr-workers) EASY_WORKERS=$2; shift ;;
    --system-tesseract) SYSTEM_TESS=1 ;;
    --skip-setup) SKIP_SETUP=1 ;;
    --skip-tests) SKIP_TESTS=1 ;;
    --dev-only) DEV_ONLY=1 ;;
    -h|--help) sed -n '2,22p' "$0"; exit 0 ;;
    *) echo "unknown option: $1 (see --help)"; exit 2 ;;
  esac
  shift
done

mkdir -p results/logs
exec > >(tee results/logs/run_iterations.txt) 2>&1
step() { echo; echo "=== $(date '+%H:%M:%S') $*"; }

# ------------------------------------------------------------------ machine size -> worker counts
OS=$(uname -s); ARCH=$(uname -m)
if [[ $OS == Darwin ]]; then
  CPUS=$(sysctl -n hw.ncpu); MEM_GB=$(( $(sysctl -n hw.memsize) / 1024 / 1024 / 1024 ))
else
  CPUS=$(nproc); MEM_GB=$(( $(awk '/MemTotal/ {print $2}' /proc/meminfo) / 1024 / 1024 ))
fi
min() { if (( $1 < $2 )); then echo "$1"; else echo "$2"; fi; }
# Tesseract workers: one image per process, single-threaded; the preprocessing (denoise, upscale to <= 4000 px)
# peaks around 1-1.5 GB per worker on the largest photos. Keep ~2 GB for the system.
: "${WORKERS:=$(min "$CPUS" $(( (MEM_GB - 2) * 2 / 3 )))}"
# EasyOCR workers: each process loads its own model and peaks around 3-4 GB (D20); give each a few threads.
: "${EASY_WORKERS:=$(min $(( CPUS / 4 )) $(( (MEM_GB - 2) / 4 )))}"
(( WORKERS < 1 )) && WORKERS=1
(( EASY_WORKERS < 1 )) && EASY_WORKERS=1
(( EASY_GPU == 1 )) && EASY_WORKERS=1  # one model on the GPU
step "Machine: $OS $ARCH, $CPUS CPUs, ${MEM_GB} GB RAM -> $WORKERS Tesseract workers, $EASY_WORKERS EasyOCR workers"

# ------------------------------------------------------------------ setup
PY=$ROOT/.venv/bin/python
if (( SKIP_SETUP == 0 )); then
  step "Python environment (.venv, Python 3.12, requirements.txt)"
  if [[ ! -x $PY ]]; then
    if command -v uv >/dev/null; then
      uv venv -p 3.12 .venv
    elif command -v python3.12 >/dev/null; then
      python3.12 -m venv .venv
    else
      echo "Neither uv nor python3.12 found; installing uv (https://docs.astral.sh/uv/) into ~/.local/bin"
      curl -LsSf https://astral.sh/uv/install.sh | sh
      export PATH="$HOME/.local/bin:$PATH"
      uv venv -p 3.12 .venv
    fi
  fi
  if command -v uv >/dev/null; then PIP=(uv pip install -p "$PY"); else PIP=("$PY" -m pip install); "$PY" -m pip install -q --upgrade pip; fi
  "${PIP[@]}" -r requirements.txt
  (( EASYOCR == 1 )) && "${PIP[@]}" easyocr

  if (( SYSTEM_TESS == 0 )) && [[ ! -x tools/tess/bin/tesseract ]]; then
    step "Tesseract 5.5.3 into tools/tess (conda-forge, the version behind the earlier results; D02)"
    case "$OS-$ARCH" in
      Darwin-arm64) PLAT=osx-arm64 ;; Darwin-x86_64) PLAT=osx-64 ;;
      Linux-x86_64) PLAT=linux-64 ;; Linux-aarch64) PLAT=linux-aarch64 ;;
      *) echo "No micromamba build for $OS-$ARCH; install Tesseract 5 yourself and pass --system-tesseract"; exit 1 ;;
    esac
    mkdir -p tools/mamba
    curl -Ls "https://micro.mamba.pm/api/micromamba/$PLAT/latest" | tar -xj -C tools/mamba bin/micromamba
    MAMBA_ROOT_PREFIX=$ROOT/tools/mamba tools/mamba/bin/micromamba create -y -p "$ROOT/tools/tess" -c conda-forge "tesseract=5.5.3"
  fi
  if (( SYSTEM_TESS == 1 )) && [[ -d tools/tess ]]; then
    echo "NOTE: tools/tess exists, and src/common.py prefers it over the tesseract on PATH."
  fi

  step "Datasets (CORD v2 via Hugging Face, SRD via Zenodo) into data/"
  if [[ ! -f data/cord/test/index.json || ! -f data/cord/validation/index.json || ! -f data/srd/homography.csv ]]; then
    "$PY" src/data.py
  else
    echo "already downloaded"
  fi
fi

[[ -x $PY ]] || { echo "No .venv; run without --skip-setup first"; exit 1; }
"$PY" -c "import sys; sys.path.insert(0, 'src'); import common, pytesseract; print('Tesseract', pytesseract.get_tesseract_version(), 'at', pytesseract.pytesseract.tesseract_cmd)"

export OMP_THREAD_LIMIT=1                                       # Tesseract: one thread per worker
export OMP_NUM_THREADS=$(( CPUS / EASY_WORKERS > 0 ? CPUS / EASY_WORKERS : 1 ))  # PyTorch threads per EasyOCR worker
(( EASY_GPU == 1 )) && export SPLITSNAP_EASYOCR_GPU=1

if (( SKIP_TESTS == 0 )); then
  step "Unit tests"
  "$PY" -m pytest -q
fi

# ------------------------------------------------------------------ iterations
step "Validation: choose the digit re-read policy and the rectification v2 mode (src/dev/iterations_dev.py)"
"$PY" src/dev/iterations_dev.py --workers "$WORKERS"
cat results/iterations_best.json

if (( DEV_ONLY == 1 )); then
  step "Stopped after validation (--dev-only)"; exit 0
fi

step "Test splits: full ablation table, earlier rows re-run on this machine (src/evaluate.py)"
if (( EASYOCR == 1 )); then
  SPLITSNAP_EASYOCR=1 "$PY" src/evaluate.py --workers "$WORKERS" --easyocr-workers "$EASY_WORKERS"
else
  "$PY" src/evaluate.py --workers "$WORKERS"
fi

step "Done"
cat <<EOF
Results to commit:
  results/summary.md, results/summary.csv, results/cord_per_receipt_f1.csv, results/predictions/
  results/iterations_best.json, results/rectify_per_image_v2_*.json
  results/logs/run_iterations.txt, results/logs/iterations_val.txt, results/logs/evaluate.txt
Rows for iterations 9-11 in results/summary.md:
  +rectify+preprocess+layout+discounts                 (iteration 9)
  +rectify+preprocess+layout+discounts+digits          (iteration 10)
  rectify v2+preprocess+layout+discounts+digits        (iteration 11)
EOF
