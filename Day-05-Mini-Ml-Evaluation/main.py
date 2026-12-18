"""Evaluate a small binary-classification example and save its metric plots."""

from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

# Dataset
X = np.array([
    [9], [2], [8], [3], [7],
    [1], [9], [4], [8], [2]
])

y = np.array([1, 0, 1, 0, 1, 0, 1, 0, 1, 0])

# Save generated charts beside this script so the output location is predictable.
RESULT_DIR = Path(__file__).resolve().parent / "result"
RESULT_DIR.mkdir(exist_ok=True)

# Train-test split
X_train = X[:8]
X_test = X[8:]

y_train = y[:8]
y_test = y[8:]


# Prevent data leakage

mean = np.mean(X_train)
std = np.std(X_train)

X_train_scaled = (X_train - mean) / std
X_test_scaled = (X_test - mean) / std


# Simple predictions

scores = X_test.flatten() / 10

prediction = []

for score in scores:
    if score >= 0.5:
        prediction.append(1)
    else:
        prediction.append(0)

prediction = np.array(prediction)


# Confusion matrix at the default 0.5 threshold

tp = tn = fp = fn = 0

for i in range(len(y_test)):

    if y_test[i] == 1 and prediction[i] == 1:
        tp += 1
    elif y_test[i] == 0 and prediction[i] == 0:
        tn += 1
    elif prediction[i] == 1:
        fp += 1
    else:
        fn += 1

print("TP:", tp, "TN:", tn)
print("FP:", fp, "FN:", fn)

# Preserve the default-threshold counts for the final report; the curve
# calculations below evaluate several different thresholds.
report_counts = (tp, tn, fp, fn)

# ROC curve

thresholds = [0, 0.25, 0.5, 0.75, 1]

tpr = []
fpr = []

for t in thresholds:

    pred = []

    for s in scores:
        pred.append(1 if s >= t else 0)

    tp = tn = fp = fn = 0

    for i in range(len(y_test)):
        if y_test[i] == 1 and pred[i] == 1:
            tp += 1
        elif y_test[i] == 1:
            fn += 1
        elif pred[i] == 1:
            fp += 1
        else:
            tn += 1

    tpr.append(tp / (tp + fn) if tp + fn else 0)
    fpr.append(fp / (fp + tn) if fp + tn else 0)

with plt.style.context("seaborn-v0_8-whitegrid"):
    fig, ax = plt.subplots(figsize=(7, 5), constrained_layout=True)
    ax.plot(fpr, tpr, color="#2563eb", linewidth=2.5, marker="o",
            markersize=7, label="Classifier")
    ax.plot([0, 1], [0, 1], color="#64748b", linestyle="--",
            linewidth=1.5, label="Random baseline")
    ax.set(
        title="Receiver Operating Characteristic",
        xlabel="False Positive Rate",
        ylabel="True Positive Rate",
        xlim=(-0.03, 1.03),
        ylim=(-0.03, 1.03),
    )
    ax.legend(loc="lower right", frameon=True)
    ax.grid(True, alpha=0.35)
    fig.savefig(RESULT_DIR / "roc_curve.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


# Precision-recall curve

precision = []
recall = []

for t in thresholds:

    pred = []

    for s in scores:
        pred.append(1 if s >= t else 0)

    tp = fp = fn = 0

    for i in range(len(y_test)):
        if y_test[i] == 1 and pred[i] == 1:
            tp += 1
        elif y_test[i] == 1:
            fn += 1
        elif pred[i] == 1:
            fp += 1

    precision.append(tp / (tp + fp) if tp + fp else 0)
    recall.append(tp / (tp + fn) if tp + fn else 0)

with plt.style.context("seaborn-v0_8-whitegrid"):
    fig, ax = plt.subplots(figsize=(7, 5), constrained_layout=True)
    ax.plot(recall, precision, color="#059669", linewidth=2.5, marker="o",
            markersize=7, label="Classifier")
    ax.set(
        title="Precision-Recall Curve",
        xlabel="Recall",
        ylabel="Precision",
        xlim=(-0.03, 1.03),
        ylim=(-0.03, 1.03),
    )
    ax.legend(loc="lower left", frameon=True)
    ax.grid(True, alpha=0.35)
    fig.savefig(RESULT_DIR / "precision_recall_curve.png", dpi=180,
                bbox_inches="tight")
    plt.close(fig)

print("Saved evaluation plots to:", RESULT_DIR)


# Cross-validation fold splitting

folds = np.array_split(np.arange(len(X)), 5)

for i in range(5):

    test = folds[i]
    train = np.concatenate(folds[:i] + folds[i+1:])

    print("Fold:", i + 1)
    print("Train:", train)
    print("Test:", test)


# Error analysis

errors = np.where(y_test != prediction)[0]

for i in errors:
    if y_test[i] == 0:
        print("False Positive")
    else:
        print("False Negative")


# Accuracy

accuracy = np.mean(y_test == prediction)


# Final report

print("\n--- EVALUATION REPORT ---")

print("Accuracy:", accuracy)
tp, tn, fp, fn = report_counts
print("TP:", tp, "TN:", tn)
print("FP:", fp, "FN:", fn)
print("Errors:", errors)