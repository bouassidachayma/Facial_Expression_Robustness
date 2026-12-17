from pathlib import Path

# Project paths
PROJECT_DIR = Path(__file__).resolve().parent.parent

DATASET_DIR = PROJECT_DIR / "dataset"
ORIGINAL_DIR = DATASET_DIR / "original"
PROCESSED_DIR = DATASET_DIR / "processed"

MODELS_DIR = PROJECT_DIR / "models"
RESULTS_DIR = PROJECT_DIR / "results"

# Dataset configuration
CLASSES = [
    "surprise",
    "fear",
    "disgust",
    "happiness",
    "sadness",
    "anger",
    "neutral"
]

NUM_CLASSES = len(CLASSES)

# Image configuration
IMAGE_SIZE = 224
IMAGE_CHANNELS = 3

# Training configuration
BATCH_SIZE = 32
RANDOM_SEED = 42
EPOCHS = 30

print("Configuration loaded successfully!")
print("Number of classes:", NUM_CLASSES)
print("Image size:", IMAGE_SIZE)
print("Batch size:", BATCH_SIZE)