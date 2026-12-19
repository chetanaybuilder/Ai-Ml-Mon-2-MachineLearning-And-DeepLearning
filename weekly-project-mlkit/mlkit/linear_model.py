"""Linear and Logistic Regression implementations."""

# Importing NumPy for numerical calculations
import numpy as np


# ============================
# Linear Regression
# ============================


# Training the Linear Regression model
def train(X, y, learning_rate=0.001, iterations=1000):

    # Initializing weight and bias
    w = 0.0
    b = 0.0

    # Calculating the number of samples
    m = len(X)

    # Performing gradient descent
    for _ in range(iterations):

        # Calculating predictions
        y_predictions = w * X + b

        # Calculating prediction errors
        errors = y_predictions - y

        # Calculating gradients
        dw = np.sum(errors * X) / m
        db = np.sum(errors) / m

        # Updating weight and bias
        w -= learning_rate * dw
        b -= learning_rate * db

    return w, b


# Making Linear Regression predictions
def predict(X, w, b):
    return w * X + b


# ===============================
# Logistic Regression
# ===============================


# Calculating sigmoid probabilities
def sigmoid(z):
    return 1 / (1 + np.exp(-z))


# Training the Logistic Regression model
def train_logistic(X, y, learning_rate=0.001, iterations=1000):

    # Initializing weight and bias
    w = 0.0
    b = 0.0

    # Calculating the number of samples
    m = len(X)

    # Performing gradient descent
    for _ in range(iterations):

        # Calculating linear scores
        z = w * X + b
        predictions = sigmoid(z)

        # Calculating prediction errors
        errors = predictions - y

        # Calculating gradients
        dw = np.sum(errors * X) / m
        db = np.sum(errors) / m

        # Updating parameters
        w -= learning_rate * dw
        b -= learning_rate * db

    return w, b


# Making Logistic Regression predictions
def predict_logistic(X, w, b, threshold=0.5):

    # Calculating prediction probabilities
    probabilities = sigmoid(w * X + b)

    # Converting probabilities into class labels
    return (probabilities >= threshold).astype(int)
