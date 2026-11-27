# config.py  — FloatTxt_BCCC_DDoSBERT_standardized
# PILOT: DDoSBERT = DistilBERT backbone + real SE gate (unmodified, byte-
# identical to TinySEED-lab/TinySEED-TinyBERT's se_distilbert.py, verified
# md5 f2773d9066f5af5d510cb4086eed52fa), evaluated under the CURRENT
# standardized protocol (manifests, 59.5/10.5/30 split, val-BA checkpoint
# selection). Everything below this line is inherited unchanged from
# FloatTxt_BCCC_DistilBERTSE_standardized/src/config.py (the standardized
# DistilBERT baseline's config) -- only se_distilbert.py and the single
# model-instantiation call in train_val.py differ (SE restored, IFA/RMT
# machinery removed since BCCC never engages either). See PROVENANCE file.
import os
import datetime

# Data paths
DATA_PATH = "/path/to/repo/core/BCCC/data/BCCC_merged_iat_fixed_clean.csv"
SYNTHETIC_REFERENCE_CSV = ""  # no column-alignment filter for detector training

# Dataset split ratios
TRAIN_RATIO = 0.7

SPLIT_MANIFEST_DATASET = "BCCC"  # -> _shared_split_src/manifests/BCCC/

VAL_RATIO = 0.105  # standardized protocol: 15% of the 70% train/val partition
TEST_RATIO = 0.30

# Chunking configuration
CHUNK_SIZE          = 50_000
TOKENIZE_CHUNK_SIZE = 2_000

# Feature selection — MI top-80 to match TinySEED sequence length (~400 tok/sample)
USE_FEATURE_SELECTION    = True
TOP_N_FEATURES           = 80
FEATURE_SELECTION_METHOD = "mutual_info"

# Model configuration
MODEL_NAME     = "distilbert-base-uncased"
TOKENIZER_NAME = "distilbert-base-uncased"
MAX_SEQ_LEN    = 512    # 80 features × ~5 tok/feat ≈ 400 tok; fits native 512
EXPAND_POSITIONAL_EMBEDDINGS = False  # native 512 positions sufficient
ORIGINAL_MAX_POSITIONS       = 512

# Model architecture improvements
HIDDEN_DROPOUT_PROB     = 0.2
ATTENTION_PROB_DROPOUT  = 0.2
CLASSIFIER_DROPOUT      = 0.3

# Squeeze-and-Excitation attention
USE_SE_ATTENTION    = True
SE_ATTENTION_LAYERS = None
SE_REDUCTION_RATIO  = 16
SE_DROPOUT          = 0.1
SE_ACTIVATION       = "relu"
SE_ATTENTION_SCALE  = True

# Tokenizers parallelism
TOKENIZERS_PARALLELISM = False

# Training configuration
BATCH_SIZE               = 32
VAL_BATCH_SIZE           = 64
INFERENCE_BATCH_SIZE     = 64
LEARNING_RATE            = 3e-5
EPOCHS                   = 12
EARLY_STOPPING_PATIENCE = 30  # standardized protocol instruction #7

# Learning rate scheduler
USE_LR_SCHEDULER = True
SCHEDULER_TYPE   = "cosine"
WARMUP_RATIO     = 0.1
WARMUP_STEPS     = 0
MIN_LR_RATIO     = 0.01

# Training process
GRADIENT_CLIPPING          = 1.0
WEIGHT_DECAY               = 0.01
SAVE_CHECKPOINTS           = True
LOG_INTERVAL               = 100

# GPU optimization
USE_MIXED_PRECISION            = True
GRADIENT_ACCUMULATION_STEPS    = 5   # match TinySEED: effective batch = 32×5 = 160

# Layer-wise training
LAYER_WISE_TRAINING    = False
TRAINABLE_LAYERS       = "all"
CUSTOM_TRAINABLE_LAYERS = []

# Output paths
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

SLURM_JOB_ID = os.environ.get("SLURM_JOB_ID")
if SLURM_JOB_ID is not None:
    MODEL_SAVE_DIR = os.path.join(PROJECT_ROOT, "models", f"job_{SLURM_JOB_ID}")
else:
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    MODEL_SAVE_DIR = os.path.join(PROJECT_ROOT, "models", f"run_{timestamp}")

LOG_DIR = os.path.join(PROJECT_ROOT, "logs")

# Hardware configuration
DEVICE          = "cuda"
NUM_WORKERS     = 4
PIN_MEMORY      = True
PREFETCH_FACTOR = 2
