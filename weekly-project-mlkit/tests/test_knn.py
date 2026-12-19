import numpy as np

from mlkit.knn import prediction, train_Knn


def test_train_knn_returns_training_data():
    X = np.array([[0.0], [1.0], [2.0]])
    y = np.array([0, 1, 1])

    trained_X, trained_y = train_Knn(X, y)

    assert np.array_equal(trained_X, X)
    assert np.array_equal(trained_y, y)


def test_prediction_returns_label_of_nearest_neighbor():
    X_train = np.array([[0.0], [1.0], [2.0]])
    y_train = np.array([0, 1, 1])
    X_test = np.array([0.1])

    result = prediction(X_train, y_train, X_test, k=1)

    assert result == 0


def test_prediction_uses_majority_vote_and_supports_string_labels():
    X_train = np.array([[0.0], [1.0], [2.0]])
    y_train = np.array(["cat", "dog", "dog"])

    result = prediction(X_train, y_train, np.array([0.1]), k=3)

    assert result == "dog"
