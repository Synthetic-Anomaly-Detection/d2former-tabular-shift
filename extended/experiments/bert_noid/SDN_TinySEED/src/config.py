# config.py
import os
import datetime

# Data paths - resolve multiple candidate locations and allow override via env
from pathlib import Path

# Candidates (common locations used across the repo)
_candidates = [
    Path("/path/to/repo/core/SDN/Detector/Bert-based/data/dataset_sdn.csv"),
    Path("/path/to/repo/core/SDN/data/dataset_sdn.csv"),
    # STANDARDIZED PROTOCOL: the two external storage candidates are inaccessible from
    # the cluster (stale the cluster paths) -- this is the canonical file
    # _shared_split_src/split_manifest.py uses.
    Path("/path/to/repo/core/SDN/data/dataset_sdn.csv"),
]

# Allow explicit override from environment (useful on cluster)
_env_path = os.environ.get("SDN_DATA_PATH")
if _env_path:
    _candidates.insert(0, Path(_env_path))

for p in _candidates:
    if p.exists():
        DATA_PATH = str(p)
        break
else:
    # Not found; keep the primary path so errors reference a sensible default
    DATA_PATH = str(_candidates[0])

# Synthetic reference alignment is opt-in so the real SDN feature set stays intact by default.
ALIGN_WITH_SYNTHETIC_REFERENCE = os.environ.get("SDN_ALIGN_SYNTHETIC_REFERENCE", "0").lower() in {"1", "true", "yes", "on"}
SYNTHETIC_REFERENCE_CSV = (
    os.environ.get(
        "SDN_SYNTHETIC_CSV",
        "/path/to/repo/core/SDN/Generator/CTGAN/output_ctgan/synthetic_sdn_ctgan.csv",
    )
    if ALIGN_WITH_SYNTHETIC_REFERENCE
    else None
)

# If DATA_PATH does not exist, raise an informative error when imported by main
if not Path(DATA_PATH).exists():
    raise FileNotFoundError(
        f"Dataset not found at any candidate path. Tried: {[str(x) for x in _candidates]}. "
        f"You can set SDN_DATA_PATH env var to point to the dataset. Current DATA_PATH={DATA_PATH}"
    )

# Dataset split ratios
TRAIN_RATIO = 0.7

SPLIT_MANIFEST_DATASET = "SDN"  # -> _shared_split_src/manifests/SDN/

VAL_RATIO = 0.105  # standardized protocol: 15% of the 70% train/val partition
TEST_RATIO = 0.30

# Chunking configuration for speed optimization
CHUNK_SIZE = 50000  # Increased for faster processing
TOKENIZE_CHUNK_SIZE = 2000  # Increased for faster tokenization

# Feature selection configuration
USE_FEATURE_SELECTION = False  # Set to True to use only top features
TOP_N_FEATURES = 200  # Number of top features to keep if selection is enabled
FEATURE_SELECTION_METHOD = "variance"  # Options: "variance", "mutual_info", "correlation"

# Model configuration
# MODEL_NAME = "distilbert-base-uncased"
# TOKENIZER_NAME = "distilbert-base-uncased"
MODEL_NAME = "huawei-noah/TinyBERT_General_6L_768D"
TOKENIZER_NAME = "huawei-noah/TinyBERT_General_6L_768D"
# MODEL_NAME = "distilbert-base-uncased-finetuned-sst-2-english"  # Pre-fine-tuned on SST-2 sentiment analysis
# TOKENIZER_NAME = "distilbert-base-uncased-finetuned-sst-2-english"
MAX_SEQ_LEN = 120  # official TinySEED repo value for this dataset (pinned 8b6152f3be)
EXPAND_POSITIONAL_EMBEDDINGS = False  # official repo value
ORIGINAL_MAX_POSITIONS = 512  # Original DistilBERT positional embedding size

# Model architecture improvements
HIDDEN_DROPOUT_PROB = 0.2  # Dropout for hidden layers
ATTENTION_PROB_DROPOUT = 0.2  # Dropout for attention layers
CLASSIFIER_DROPOUT = 0.3  # Dropout for classifier head

# Squeeze and Excitation Attention Configuration
USE_SE_ATTENTION = False  # Enable squeeze and excitation attention
SE_ATTENTION_LAYERS = None  # List of layer indices to add SE attention to (None for all layers)
SE_REDUCTION_RATIO = 16  # Ratio for reducing channels in excitation path
SE_DROPOUT = 0.1  # Dropout for SE attention layers
SE_ACTIVATION = "relu"  # Activation function for SE attention ("relu", "gelu", "swish")
SE_ATTENTION_SCALE = True  # Whether to use learnable attention scaling

# Intra-Feature Attention (IFA) — TP-BERTa second component
USE_IFA       = False  # disable IFA: consistently hurts real-test F1 on SDN
IFA_N_HEADS   = 4      # attention heads (d_model=768 → 192 per head)
IFA_DROPOUT   = 0.1    # dropout inside IFA

# Bin jitter augmentation — on-the-fly training noise to improve synthetic generalisation
# Each feature bin token is randomly shifted by ±BIN_JITTER_RANGE with probability BIN_JITTER_PROB
BIN_JITTER_PROB  = 0.1   # per-feature jitter probability
BIN_JITTER_RANGE = 1     # max bins to shift (uniform in [-range, +range])

# Tokenizers parallelism setting to avoid warnings
TOKENIZERS_PARALLELISM = False  # Set to False to avoid forking issues with DataLoader

# Training configuration - OPTIMIZED FOR A100 GPU (40GB)
BATCH_SIZE = 128  # Reduced from 512 to prevent OOM on 40GB A100
VAL_BATCH_SIZE = 256  # Reduced from 1024 for memory efficiency
INFERENCE_BATCH_SIZE = 256  # Reduced from 1024 for memory efficiency
LEARNING_RATE = 3e-5  # Reduced from 3e-5 for better stability
EPOCHS = 10
EARLY_STOPPING_PATIENCE = 30  # standardized protocol instruction #7

# Learning Rate Scheduler Configuration
USE_LR_SCHEDULER = True
SCHEDULER_TYPE = "cosine"  # Options: "cosine", "linear", "step", "plateau"
WARMUP_RATIO = 0.1
WARMUP_STEPS = 0  # Will be calculated based on total steps
MIN_LR_RATIO = 0.01  # Minimum LR as ratio of initial LR

# Training process
GRADIENT_CLIPPING = 1.0
WEIGHT_DECAY = 0.01
SAVE_CHECKPOINTS = True
LOG_INTERVAL = 50  # Increased from 10 for less frequent logging overhead

# GPU Optimization settings - OPTIMIZED FOR A100 GPU (40GB)
USE_MIXED_PRECISION = True  # Enable mixed precision training for faster training
GRADIENT_ACCUMULATION_STEPS = 4  # Increased to maintain effective batch size while preventing OOM

# Layer-wise training configuration
LAYER_WISE_TRAINING = False  # Set to True to enable layer-wise training
TRAINABLE_LAYERS = "all"  # Options: "all", "classifier_only", "last_N" (e.g., "last_2"), "custom"
CUSTOM_TRAINABLE_LAYERS = []  # List of specific layer names to train (used when TRAINABLE_LAYERS="custom")

# Output paths - Always resolve relative to project root
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Add unique identifier (SLURM job ID or timestamp) to model save dir
SLURM_JOB_ID = os.environ.get("SLURM_JOB_ID")
if SLURM_JOB_ID is not None:
    # SLURM job environment
    MODEL_SAVE_DIR = os.path.join(PROJECT_ROOT, "models", f"job_{SLURM_JOB_ID}")
else:
    # Fallback to timestamp for new runs
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    MODEL_SAVE_DIR = os.path.join(PROJECT_ROOT, "models", f"run_{timestamp}")

LOG_DIR = os.path.join(PROJECT_ROOT, "logs")

# Hardware configuration - OPTIMIZED FOR A100 GPU (40GB)
DEVICE = "cuda"  # or "cpu", program will select cuda if available
NUM_WORKERS = 8
PIN_MEMORY = True  # Enabled for faster GPU transfer
PREFETCH_FACTOR = 4


# Restrict the inputs to the columns present in the outputs of all five generators
# (drops address and timestamp fields that the generated data lack), matching the tabular detectors.
SYNTHETIC_REFERENCE_CSV = "/path/to/repo/extended/experiments/bert_noid/refs/SDN_common_cols.csv"
