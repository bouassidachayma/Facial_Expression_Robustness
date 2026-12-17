from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent

DATASET_DIR = PROJECT_DIR / "dataset"
ORIGINAL_DIR = DATASET_DIR / "original"
PROCESSED_DIR = DATASET_DIR / "processed"

NOTEBOOKS_DIR = PROJECT_DIR / "notebooks"
MODELS_DIR = PROJECT_DIR / "models"
RESULTS_DIR = PROJECT_DIR / "results"

for folder in [
    ORIGINAL_DIR,
    PROCESSED_DIR,
    NOTEBOOKS_DIR,
    MODELS_DIR,
    RESULTS_DIR
]:
    folder.mkdir(parents=True, exist_ok=True)

print("Project directories configured successfully!")

print("\nDataset location:", DATASET_DIR)
print("Original dataset:", ORIGINAL_DIR)
print("Processed dataset:", PROCESSED_DIR)