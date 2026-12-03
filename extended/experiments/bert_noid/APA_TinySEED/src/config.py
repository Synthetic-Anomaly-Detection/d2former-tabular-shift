# config.py
import os
from pathlib import Path

# Data paths - resolve multiple candidate locations and allow override via env
_candidates = [
	Path("/path/to/repo/core/APA/Detector/Bert-based/data/APA-DDoS-Dataset.csv"),
	Path("/path/to/repo/core/APA/data/APA-DDoS-Dataset.csv"),
	Path("/path/to/repo/core/APA/data/APA-DDoS-Dataset.csv"),
]

_env_path = os.environ.get("APA_DATA_PATH")
if _env_path:
	_candidates.insert(0, Path(_env_path))

for p in _candidates:
	if p.exists():
		DATA_PATH = str(p)
		break
else:
	DATA_PATH = str(_candidates[0])

_synthetic_candidates = [
	Path("/path/to/repo/core/APA/Generator/CTGAN/output_ctgan/synthetic_apa_ctgan.csv"),
	Path("/path/to/repo/core/APA/Detector/Bert-based/data/synthetic_apa_ctgan.csv"),
	Path("/path/to/repo/core/APA/Generator/CTGAN/output_ctgan/synthetic_apa_ctgan.csv"),
]

_env_syn = os.environ.get("APA_SYNTHETIC_REFERENCE_CSV")
if _env_syn:
	_synthetic_candidates.insert(0, Path(_env_syn))

for p in _synthetic_candidates:
	if p.exists():
		SYNTHETIC_REFERENCE_CSV = str(p)
		break
else:
	# STANDARDIZED PROTOCOL: none of the original candidates exist any more
	# (the CTGAN output layout moved from output_ctgan/ to
	# output_perclass/) -- defaulting to a guessed/stale path here would
	# crash preprocess_tokenize.py's pd.read_csv() the moment it tries to
	# actually run (as opposed to loading a pre-built cache). Disabled
	# rather than pointed at a guess; feature-set alignment with generator
	# outputs is orthogonal to the split-manifest protocol change and
	# should be reconciled deliberately before the final (non-smoke-test)
	# run.
	SYNTHETIC_REFERENCE_CSV = None

SPLIT_MANIFEST_DATASET = "APA"  # -> _shared_split_src/manifests/APA/{train,val,test}_row_ids.npy

if not Path(DATA_PATH).exists():
	raise FileNotFoundError(
		f"APA dataset not found at any candidate path. Tried: {[str(x) for x in _candidates]}. "
		f"Set APA_DATA_PATH to override. Current DATA_PATH={DATA_PATH}"
	)

# Dataset split ratios (informational only when SPLIT_MANIFEST_DATASET is
# set -- actual split comes from the manifest: 59.5/10.5/30 of total)
TRAIN_RATIO = 0.595
VAL_RATIO = 0.105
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
MAX_SEQ_LEN = 70  # official TinySEED repo value for this dataset (pinned 8b6152f3be)
EXPAND_POSITIONAL_EMBEDDINGS = False  # official repo value
ORIGINAL_MAX_POSITIONS = 512  # Original DistilBERT positional embedding size

# Model architecture improvements
HIDDEN_DROPOUT_PROB = 0.2  # Dropout for hidden layers
ATTENTION_PROB_DROPOUT = 0.2  # Dropout for attention layers
CLASSIFIER_DROPOUT = 0.3  # Dropout for classifier head

# Squeeze and Excitation Attention Configuration
USE_SE_ATTENTION = True  # Enable squeeze and excitation attention
SE_ATTENTION_LAYERS = None  # List of layer indices to add SE attention to (None for all layers)
SE_REDUCTION_RATIO = 16  # Ratio for reducing channels in excitation path
SE_DROPOUT = 0.1  # Dropout for SE attention layers
SE_ACTIVATION = "relu"  # Activation function for SE attention ("relu", "gelu", "swish")
SE_ATTENTION_SCALE = True  # Whether to use learnable attention scaling

# Tokenizers parallelism setting to avoid warnings
TOKENIZERS_PARALLELISM = False  # Set to False to avoid forking issues with DataLoader

# Training configuration - OPTIMIZED FOR A100 GPU (40GB)
BATCH_SIZE = 128  # Reduced from 512 to prevent OOM on 40GB A100
VAL_BATCH_SIZE = 256  # Reduced from 1024 for memory efficiency
INFERENCE_BATCH_SIZE = 256  # Reduced from 1024 for memory efficiency
LEARNING_RATE = 3e-5  # Reduced from 3e-5 for better stability
EPOCHS = 6  # restored to original recipe (instruction #6) after the smoke test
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

# Keep one canonical checkpoint location so the latest trained model always
# overwrites the previous one instead of creating a new job-specific tree.
MODEL_SAVE_DIR = os.path.join(PROJECT_ROOT, "models", "latest")

LOG_DIR = os.path.join(PROJECT_ROOT, "logs")

# Hardware configuration - OPTIMIZED FOR A100 GPU (40GB)
DEVICE = "cuda"  # or "cpu", program will select cuda if available
NUM_WORKERS = 8
PIN_MEMORY = True  # Enabled for faster GPU transfer
PREFETCH_FACTOR = 4

# Restrict the inputs to the columns present in the outputs of all five generators
# (drops address and timestamp fields that the generated data lack), matching the tabular detectors.
SYNTHETIC_REFERENCE_CSV = "/path/to/repo/extended/experiments/bert_noid/refs/APA_common_cols.csv"
