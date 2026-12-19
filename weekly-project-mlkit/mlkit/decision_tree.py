"""Decision tree implementations."""

#importing numpy for calculations
import numpy as np


# ============================
# Gini Impurity
# ============================

def gini_impurity(y):

    classes, counts = np.unique(y, return_counts=True)
    probabilities = counts / len(y)

    return 1 - np.sum(probabilities ** 2)


# ============================
# Best Split
# ============================

def best_split(X, y):

    best_gini = float("inf")
    best_feature = None
    best_threshold = None

    n_features = X.shape[1]

    for feature in range(n_features):

        thresholds = np.unique(X[:, feature])

        for threshold in thresholds:

            left_mask = X[:, feature] <= threshold
            right_mask = ~left_mask

            if not np.any(left_mask) or not np.any(right_mask):
                continue

            left_gini = gini_impurity(y[left_mask])
            right_gini = gini_impurity(y[right_mask])

            weighted_gini = (
                np.sum(left_mask) / len(y) * left_gini
                + np.sum(right_mask) / len(y) * right_gini
            )

            if weighted_gini < best_gini:
                best_gini = weighted_gini
                best_feature = feature
                best_threshold = threshold

    return best_feature, best_threshold


# ============================
# Building the Decision Tree
# ============================

def train_tree(X, y, depth=0, max_depth=5, min_samples=2):

    # Finding the majority class
    classes, counts = np.unique(y, return_counts=True)
    majority_class = classes[np.argmax(counts)]

    # Checking stopping conditions
    if len(classes) == 1 or depth >= max_depth or len(y) < min_samples:
        return {"value": majority_class}

    # Finding the best split
    feature, threshold = best_split(X, y)

    if feature is None:
        return {"value": majority_class}

    # Dividing the dataset
    left_mask = X[:, feature] <= threshold
    right_mask = ~left_mask

    # Building child branches recursively
    return {
        "feature": feature,
        "threshold": threshold,
        "left": train_tree(
            X[left_mask], y[left_mask], depth + 1, max_depth, min_samples
        ),
        "right": train_tree(
            X[right_mask], y[right_mask], depth + 1, max_depth, min_samples
        )
    }


# ============================
# Making Predictions
# ============================

def predict_one(x, tree):

    if "value" in tree:
        return tree["value"]

    if x[tree["feature"]] <= tree["threshold"]:
        return predict_one(x, tree["left"])

    return predict_one(x, tree["right"])


def predict_tree(X, tree):

    return np.array([predict_one(x, tree) for x in X])