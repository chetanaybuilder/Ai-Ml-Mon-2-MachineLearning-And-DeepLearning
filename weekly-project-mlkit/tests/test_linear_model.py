import numpy as np

from mlkit.linear_model import (
    predict,
    predict_logistic,
    sigmoid,
    train,
    train_logistic,
)


def test_linear_regression_fits_a_line():
    X = np.array([0.0, 1.0, 2.0, 3.0])
    y = 2.0 * X + 1.0

    weight, bias = train(X, y, learning_rate=0.1, iterations=1000)

    assert np.allclose(predict(X, weight, bias), y, atol=1e-2)


def test_logistic_regression_predicts_binary_classes():
    X = np.array([-3.0, -2.0, -1.0, 1.0, 2.0, 3.0])
    y = np.array([0, 0, 0, 1, 1, 1])

    weights = train_logistic(X, y, learning_rate=0.1, iterations=1500)

    assert np.array_equal(predict_logistic(X, *weights), y)


def test_sigmoid_returns_probabilities_for_scalar_and_array_inputs():
    assert sigmoid(0.0) == 0.5
    assert np.allclose(sigmoid(np.array([-2.0, 2.0])), [0.11920292, 0.88079708])
