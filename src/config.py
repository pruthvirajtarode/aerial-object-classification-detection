import os
from pathlib import Path

# Root directory of the project (this file is in src/)
ROOT_DIR = Path(__file__).resolve().parents[1]

# Classification dataset paths
CLASS_DATASET_DIR = ROOT_DIR / "classification_dataset"
TRAIN_DIR = CLASS_DATASET_DIR / "train"
VALID_DIR = CLASS_DATASET_DIR / "valid"
TEST_DIR = CLASS_DATASET_DIR / "test"

# Image settings
IMG_HEIGHT = 224
IMG_WIDTH = 224
IMG_CHANNELS = 3
INPUT_SHAPE = (IMG_HEIGHT, IMG_WIDTH, IMG_CHANNELS)

# Training hyperparameters
BATCH_SIZE = 32
EPOCHS = 25
LEARNING_RATE = 1e-4

# Models directory
MODELS_DIR = ROOT_DIR / "models"
os.makedirs(MODELS_DIR, exist_ok=True)

CUSTOM_MODEL_PATH = MODELS_DIR / "best_custom_cnn.h5"
TL_MODEL_PATH = MODELS_DIR / "best_transfer_learning.h5"
BEST_OVERALL_MODEL_PATH = MODELS_DIR / "best_overall.h5"

# Output / reports directory
REPORTS_DIR = ROOT_DIR / "reports"
os.makedirs(REPORTS_DIR, exist_ok=True)
