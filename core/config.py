from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
KNOWLEDGE_BASE_PATH = DATA_DIR / "base_connaissances_medicales.jsonl"

IMAGE_SIZE = 224
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15
RANDOM_SEED = 42

CLASS_NAMES = ["Abrasions","Bruises","Burns","Cut","Ingrown_nails","Laceration","Stab_wound"]
NUM_CLASSES = len(CLASS_NAMES)

BATCH_SIZE = 32
LEARNING_RATE = 1e-3
NUM_EPOCHS = 50
EARLY_STOPPING_PATIENCE = 7
WEIGHT_DECAY = 1e-4
DEVICE = "cuda"

TOP_K_SIMILAR = 5
OOD_THRESHOLD = None

MLFLOW_TRACKING_URI = "http://localhost:5000"
MLFLOW_EXPERIMENT_CLASSIFIER = "wound-classification"
MLFLOW_EXPERIMENT_AUTOENCODER = "autoencoder-anomaly"
OLLAMA_MODEL = "llama3.2"
OLLAMA_HOST = "http://localhost:11434"
