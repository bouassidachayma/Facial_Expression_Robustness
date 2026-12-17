from results_logger import save_results, calculate_degradation

# Artificial example data for testing only
results = [
    {
        "model": "SVM",
        "condition": "original",
        "accuracy": 0.85,
        "f1_score": 0.84
    },
    {
        "model": "SVM",
        "condition": "blur",
        "accuracy": 0.75,
        "f1_score": 0.74
    }
]

df = save_results(results)

degradation = calculate_degradation(0.85, 0.75)

print("\nAccuracy degradation:", degradation, "percentage points")
print(df)