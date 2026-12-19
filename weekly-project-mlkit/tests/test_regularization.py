import numpy as np

from mlkit.regularization import (
    predict_lasso,
    predict_ridge,
    train_lasso,
    train_ridge,
)


def _linear_data():
    X = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
    y = 4.0 * X + 2.0
    return X, y


def test_ridge_without_penalty_fits_linear_data():
    X, y = _linear_data()

    weights = train_ridge(
        X, y, learning_rate=0.05, iterations=1000, alpha=0.0
    )

    assert np.allclose(predict_ridge(X, *weights), y, atol=1e-2)


def test_lasso_without_penalty_fits_linear_data():
    X, y = _linear_data()

    weights = train_lasso(
        X, y, learning_rate=0.05, iterations=1000, alpha=0.0
    )

    assert np.allclose(predict_lasso(X, *weights), y, atol=1e-2)


def test_ridge_and_lasso_predictions_have_one_value_per_sample():
    X, y = _linear_data()

    ridge = train_ridge(X, y, learning_rate=0.05, iterations=500, alpha=0.01)
    lasso = train_lasso(X, y, learning_rate=0.05, iterations=500, alpha=0.01)

    assert predict_ridge(X, *ridge).shape == y.shape
    assert predict_lasso(X, *lasso).shape == y.shape
