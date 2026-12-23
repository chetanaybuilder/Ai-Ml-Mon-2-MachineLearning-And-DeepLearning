# 1. import
import numpy as np


# 2. Dataset
X = np.array([
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1]
], dtype=float)

y = np.array([0, 1, 1, 0])


# 3. Initialize weights and biases
rng = np.random.default_rng(42)

W1 = rng.normal(0, 1, (2, 8))
b1 = np.zeros((1, 8))

W2 = rng.normal(0, 1, (8, 2))
b2 = np.zeros((1, 2))


# 4. Training
for epoch in range(3000):

    # Forward propagation
    z1 = X @ W1 + b1
    a1 = np.maximum(0, z1)
    logits = a1 @ W2 + b2

    # Calculate loss
    exp = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs = exp / exp.sum(axis=1, keepdims=True)

    loss = -np.log(probs[np.arange(len(y)), y] + 1e-9).mean()

    # Backpropagation
    dz2 = probs.copy()
    dz2[np.arange(len(y)), y] -= 1
    dz2 /= len(y)

    dW2 = a1.T @ dz2
    db2 = dz2.sum(axis=0, keepdims=True)

    dz1 = (dz2 @ W2.T) * (z1 > 0)

    dW1 = X.T @ dz1
    db1 = dz1.sum(axis=0, keepdims=True)

    # Update parameters
    W1 -= 0.1 * dW1
    b1 -= 0.1 * db1
    W2 -= 0.1 * dW2
    b2 -= 0.1 * db2


# 5. Predictions
z1 = X @ W1 + b1
a1 = np.maximum(0, z1)
logits = a1 @ W2 + b2

predictions = np.argmax(logits, axis=1)

print("Predictions:", predictions)
print("Actual:     ", y)
print("Final loss: ", loss)
print("Accuracy:   ", np.mean(predictions == y) * 100, "%")