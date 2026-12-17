from evaluation import display_results

# Example actual labels
y_true = [0, 1, 2, 3, 4, 5, 6, 0, 1, 2]

# Example predicted labels
y_pred = [0, 1, 2, 3, 4, 5, 6, 1, 1, 2]

class_names = [
    "surprise",
    "fear",
    "disgust",
    "happiness",
    "sadness",
    "anger",
    "neutral"
]

display_results(y_true, y_pred, class_names)