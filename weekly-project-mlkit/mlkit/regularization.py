"""Ridge and Lasso Regression implementations."""

# Importing NumPy for numerical calculations
import numpy as np


# ============================
# Ridge Regression
# ============================

# Training the Ridge Regression model
def train_ridge(X, y, learning_rate=0.001, iterations=1000, alpha=0.1):

    # Initializing weight and bias
    w = 0.0
    b = 0.0

    # Calculating number of samples
    m = len(X)

    # Performing gradient descent
    for _ in range(iterations):

        # Calculating predictions
        predictions = w * X + b

        # Calculating errors
        errors = predictions - y

        # Calculating gradients
        dw = np.sum(errors * X) / m + 2 * alpha * w
        db = np.sum(errors) / m

        # Updating parameters
        w -= learning_rate * dw
        b -= learning_rate * db

    return w, b


# Making Ridge Regression predictions
def predict_ridge(X, w, b):
    return w * X + b


# ============================
# Lasso Regression
# ============================

# Training the Lasso Regression model
def train_lasso(X, y, learning_rate=0.001, iterations=1000, alpha=0.1):

    # Initializing weight and bias
    w = 0.0
    b = 0.0

    # Calculating number of samples
    m = len(X)

    # Performing gradient descent
    for _ in range(iterations):

        # Calculating predictions
        predictions = w * X + b

        # Calculating errors
        errors = predictions - y

        # Calculating gradients
        dw = np.sum(errors * X) / m + alpha * np.sign(w)
        db = np.sum(errors) / m

        # Updating parameters
        w -= learning_rate * dw
        b -= learning_rate * db

    return w, b


# Making Lasso Regression predictions
def predict_lasso(X, w, b):
    return w * X + b
