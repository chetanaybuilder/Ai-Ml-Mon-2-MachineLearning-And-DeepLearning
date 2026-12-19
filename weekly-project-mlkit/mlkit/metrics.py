"""Machine Learning Evaluation Metrics."""

import numpy as np


# ============================
# Confusion Matrix
# ============================

def confusion_matrix(y_true, y_pred):

    classes = np.unique(np.concatenate((y_true, y_pred)))

    matrix = np.zeros((len(classes), len(classes)), dtype=int)

    for actual, predicted in zip(y_true, y_pred):

        actual_index = np.where(classes == actual)[0][0]
        predicted_index = np.where(classes == predicted)[0][0]

        matrix[actual_index, predicted_index] += 1

    return matrix


# ============================
# Accuracy
# ============================

def accuracy(y_true, y_pred):

    return np.mean(y_true == y_pred)


# ============================
# Precision
# ============================

def precision(y_true, y_pred):

    tp = np.sum((y_true == 1) & (y_pred == 1))
    fp = np.sum((y_true != 1) & (y_pred == 1))

    return tp / (tp + fp) if (tp + fp) > 0 else 0.0


# ============================
# Recall
# ============================

def recall(y_true, y_pred):

    tp = np.sum((y_true == 1) & (y_pred == 1))
    fn = np.sum((y_true == 1) & (y_pred != 1))

    return tp / (tp + fn) if (tp + fn) > 0 else 0.0


# ============================
# F1 Score
# ============================

def f1_score(y_true, y_pred):

    p = precision(y_true, y_pred)
    r = recall(y_true, y_pred)

    return 2 * p * r / (p + r) if (p + r) > 0 else 0.0