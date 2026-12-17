import pandas as pd
from pathlib import Path

from config import RESULTS_DIR


def save_results(results, filename="model_comparison.csv"):
    """
    Save model evaluation results to a CSV file.
    """

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    file_path = RESULTS_DIR / filename

    df = pd.DataFrame(results)

    df.to_csv(file_path, index=False)

    print("Results saved successfully!")
    print("File location:", file_path)

    return df


def calculate_degradation(original_accuracy, altered_accuracy):
    """
    Calculate accuracy degradation in percentage points.
    """

    return (original_accuracy - altered_accuracy) * 100