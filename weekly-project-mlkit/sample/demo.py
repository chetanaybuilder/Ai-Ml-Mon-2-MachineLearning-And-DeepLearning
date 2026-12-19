"""A small end-to-end walkthrough of the implemented MLKit APIs."""

import numpy as np

from mlkit.decision_tree import predict_tree, train_tree
from mlkit.knn import prediction, train_Knn
from mlkit.linear_model import predict, predict_logistic, train, train_logistic
from mlkit.metrics import accuracy, confusion_matrix, f1_score, precision, recall
from mlkit.regularization import (
    predict_lasso,
    predict_ridge,
    train_lasso,
    train_ridge,
)


def main():
    X = np.array([0.0, 1.0, 2.0, 3.0])
    y = np.array([1.0, 3.0, 5.0, 7.0])
    weight, bias = train(X, y, learning_rate=0.1, iterations=1000)
    regression_predictions = predict(X, weight, bias)
    print("Linear regression:", np.round(regression_predictions, 2))

    ridge_weights = train_ridge(
        X, y, learning_rate=0.05, iterations=1000, alpha=0.01
    )
    lasso_weights = train_lasso(
        X, y, learning_rate=0.05, iterations=1000, alpha=0.01
    )
    print("Ridge regression:", np.round(predict_ridge(X, *ridge_weights), 2))
    print("Lasso regression:", np.round(predict_lasso(X, *lasso_weights), 2))

    neighbor_features = np.array([[0.0], [1.0], [2.0]])
    neighbor_labels = np.array([0, 1, 1])
    neighbor_features, neighbor_labels = train_Knn(
        neighbor_features, neighbor_labels
    )
    print(
        "KNN prediction:",
        prediction(neighbor_features, neighbor_labels, np.array([0.2]), k=1),
    )

    binary_targets = np.array([0, 0, 0, 1, 1, 1])
    binary_features = np.array([-3.0, -2.0, -1.0, 1.0, 2.0, 3.0])
    logistic_weights = train_logistic(
        binary_features, binary_targets, learning_rate=0.1, iterations=1000
    )
    logistic_predictions = predict_logistic(
        binary_features, *logistic_weights
    )
    print("Logistic regression:", logistic_predictions)

    tree_features = np.array([[0.0], [1.0], [2.0], [3.0], [4.0], [5.0]])
    tree_targets = np.array([0, 0, 0, 1, 1, 1])
    tree = train_tree(tree_features, tree_targets, max_depth=3)
    tree_predictions = predict_tree(tree_features, tree)

    print("Decision tree:", tree_predictions)
    print("Accuracy:", accuracy(tree_targets, tree_predictions))
    print("Confusion matrix:\n", confusion_matrix(tree_targets, tree_predictions))
    print(
        "Precision / recall / F1:",
        precision(tree_targets, tree_predictions),
        recall(tree_targets, tree_predictions),
        f1_score(tree_targets, tree_predictions),
    )

if __name__ == "__main__":
    main()
