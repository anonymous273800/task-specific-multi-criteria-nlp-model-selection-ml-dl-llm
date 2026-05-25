#!/bin/bash
#SBATCH -J arabic_text_cls_arabert
#SBATCH -o arabic_text_cls_arabert.%j.out
#SBATCH -e arabic_text_cls_arabert.%j.err
#SBATCH -p gpu-a100
#SBATCH --mem=64G
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 48:00:00
#SBATCH -A CCR25027
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=ShairaAbu-Shaira@my.unt.edu

set -euo pipefail

# ============================================================
# Arabic Text Classification Benchmark SLURM Job
# ============================================================
# Runs:
#   arabic_text_classification_with_arabert.py
#
# This is a single-process Python job, not MPI.
# Therefore, we run python directly, not ibrun/mpirun.
# ============================================================

# -----------------------------
# 1. Load modules
# -----------------------------
module load python3/3.9.7
module load cuda/11.4

# -----------------------------
# 2. Project paths
# -----------------------------
PROJECT_ROOT="/work/10879/mabushaira/ls6/002ArabicTextClassificationAraBERT"
ENV_DIR="$PROJECT_ROOT/arabic_text_cls_env_ara"
SCRIPT_DIR="$PROJECT_ROOT"
SCRIPT_NAME="arabic_text_classification_with_arabert.py"

# -----------------------------
# 3. Activate environment
# -----------------------------
source "$ENV_DIR/bin/activate"

# Add project root to Python path
export PYTHONPATH="$PROJECT_ROOT:${PYTHONPATH:-}"

# Keep Hugging Face and model caches inside the project directory
# to avoid filling $HOME.
export HF_HOME="$PROJECT_ROOT/huggingface_cache"
export TRANSFORMERS_CACHE="$PROJECT_ROOT/huggingface_cache/transformers"
export HF_DATASETS_CACHE="$PROJECT_ROOT/huggingface_cache/datasets"
mkdir -p "$HF_HOME" "$TRANSFORMERS_CACHE" "$HF_DATASETS_CACHE"

# Reduce Hugging Face tokenizer warnings
export TOKENIZERS_PARALLELISM=false

# Reduce TensorFlow informational logs
export TF_CPP_MIN_LOG_LEVEL=2

# Thread settings for NumPy / SciPy / scikit-learn / TensorFlow CPU parts.
export OMP_NUM_THREADS=16
export MKL_NUM_THREADS=16
export OPENBLAS_NUM_THREADS=16
export NUMEXPR_NUM_THREADS=16

# -----------------------------
# 4. Preflight checks
# -----------------------------
echo "============================================================"
echo "SLURM job started"
echo "Date: $(date)"
echo "Job ID: ${SLURM_JOB_ID:-N/A}"
echo "Node list: ${SLURM_NODELIST:-N/A}"
echo "Project root: $PROJECT_ROOT"
echo "Environment: $ENV_DIR"
echo "Script directory: $SCRIPT_DIR"
echo "Script name: $SCRIPT_NAME"
echo "============================================================"

echo "Checking required files..."
test -d "$PROJECT_ROOT" || { echo "ERROR: PROJECT_ROOT does not exist: $PROJECT_ROOT"; exit 1; }
test -d "$ENV_DIR" || { echo "ERROR: ENV_DIR does not exist: $ENV_DIR"; exit 1; }
test -f "$SCRIPT_DIR/$SCRIPT_NAME" || { echo "ERROR: Python script not found: $SCRIPT_DIR/$SCRIPT_NAME"; exit 1; }
test -f "$SCRIPT_DIR/arabic_dataset_classifiction.csv" || { echo "ERROR: Dataset file not found in $SCRIPT_DIR"; exit 1; }

echo "Python executable:"
which python

echo "Python version:"
python -V

echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-Not set}"

echo "GPU check:"
if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi
else
    echo "nvidia-smi not found. If running only classical models, this may be acceptable."
fi

echo "Python package preflight:"
python - <<'PY'
import sys
print("Python:", sys.version)

required = [
    ("numpy", "numpy"),
    ("pandas", "pandas"),
    ("scipy", "scipy"),
    ("sklearn", "scikit-learn"),
    ("matplotlib", "matplotlib"),
    ("nltk", "nltk"),
    ("joblib", "joblib"),
    ("psutil", "psutil"),
    ("jinja2", "jinja2"),
    ("sympy", "sympy"),
    ("regex", "regex"),
    ("requests", "requests"),
    ("urllib3", "urllib3"),
    ("tqdm", "tqdm"),
]

missing = []
for module_name, package_name in required:
    try:
        __import__(module_name)
        print(f"{package_name}: OK")
    except Exception as e:
        print(f"{package_name}: MISSING/FAILED -> {e}")
        missing.append(package_name)

try:
    import tensorflow as tf
    print("tensorflow:", tf.__version__)
    print("tensorflow GPUs:", tf.config.list_physical_devices("GPU"))
except Exception as e:
    print("tensorflow: MISSING/FAILED ->", e)
    missing.append("tensorflow")

try:
    import torch
    print("torch:", torch.__version__)
    print("torch CUDA available:", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("torch GPU:", torch.cuda.get_device_name(0))
except Exception as e:
    print("torch: MISSING/FAILED ->", e)
    missing.append("torch")

try:
    import transformers
    print("transformers:", transformers.__version__)
except Exception as e:
    print("transformers: MISSING/FAILED ->", e)
    missing.append("transformers")

try:
    import accelerate
    print("accelerate:", accelerate.__version__)
except Exception as e:
    print("accelerate: MISSING/FAILED ->", e)
    missing.append("accelerate")

try:
    import datasets
    print("datasets:", datasets.__version__)
except Exception as e:
    print("datasets: MISSING/FAILED ->", e)
    missing.append("datasets")

try:
    import evaluate
    print("evaluate: OK")
except Exception as e:
    print("evaluate: MISSING/FAILED ->", e)
    missing.append("evaluate")

try:
    import sentence_transformers
    print("sentence-transformers: OK")
except Exception as e:
    print("sentence-transformers: MISSING/FAILED ->", e)
    missing.append("sentence-transformers")

if missing:
    print("ERROR: Missing or failed packages:", sorted(set(missing)))
    raise SystemExit(1)

print("All required package checks passed.")
PY

# -----------------------------
# 5. Run benchmark
# -----------------------------
cd "$SCRIPT_DIR"

echo "============================================================"
echo "Running benchmark"
echo "Working directory: $(pwd)"
echo "Command: python $SCRIPT_NAME"
echo "============================================================"

python "$SCRIPT_NAME"

echo "============================================================"
echo "Job completed successfully"
echo "Date: $(date)"
echo "Outputs saved under:"
echo "$SCRIPT_DIR/arabic_text_classification_outputs"
echo "============================================================"