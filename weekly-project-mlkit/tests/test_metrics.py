import numpy as np

from mlkit.metrics import accuracy, confusion_matrix, f1_score, precision, recall


def test_confusion_matrix_uses_actual_rows_and_predicted_columns():
    y_true = np.array([1, 0, 1, 1])
    y_pred = np.array([1, 0, 0, 1])

    assert np.array_equal(
        confusion_matrix(y_true, y_pred),
        np.array([[1, 0], [1, 2]]),
    )


def test_binary_classification_metrics():
    y_true = np.array([1, 0, 1, 1])
    y_pred = np.array([1, 0, 0, 1])

    assert accuracy(y_true, y_pred) == 0.75
    assert precision(y_true, y_pred) == 1.0
    assert recall(y_true, y_pred) == 2 / 3
    assert np.isclose(f1_score(y_true, y_pred), 0.8)


def test_precision_recall_and_f1_are_zero_when_no_positive_predictions():
    y_true = np.array([1, 0, 1])
    y_pred = np.array([0, 0, 0])

    assert precision(y_true, y_pred) == 0.0
    assert recall(y_true, y_pred) == 0.0
    assert f1_score(y_true, y_pred) == 0.0
