import numpy as np

from mlkit.decision_tree import (
    best_split,
    gini_impurity,
    predict_tree,
    train_tree,
)


def test_gini_impurity_for_pure_and_mixed_nodes():
    assert gini_impurity(np.array([1, 1, 1])) == 0.0
    assert gini_impurity(np.array([0, 0, 1, 1])) == 0.5


def test_best_split_separates_ordered_classes():
    X = np.array([[0.0], [1.0], [2.0], [3.0]])
    y = np.array([0, 0, 1, 1])

    feature, threshold = best_split(X, y)

    assert feature == 0
    assert threshold == 1.0


def test_decision_tree_predicts_training_samples():
    X = np.array([[0.0], [1.0], [2.0], [3.0]])
    y = np.array([0, 0, 1, 1])

    tree = train_tree(X, y, max_depth=3)

    assert np.array_equal(predict_tree(X, tree), y)
