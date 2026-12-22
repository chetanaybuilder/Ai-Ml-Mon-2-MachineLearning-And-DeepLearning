import numpy as np


# 1. TENSOR

def tensor(data, parents=(), backward_fn=None):
    data = np.asarray(data, dtype=float)

    return {
        "data": data,
        "grad": np.zeros_like(data),
        "parents": parents,
        "backward_fn": backward_fn
    }


# 2. CONVERT INPUT

def as_tensor(x):
    return x if isinstance(x, dict) else tensor(x)


# 3. UNBROADCAST GRADIENT

def unbroadcast(grad, shape):
    while grad.ndim > len(shape):
        grad = grad.sum(axis=0)

    for i, size in enumerate(shape):
        if size == 1 and grad.shape[i] != 1:
            grad = grad.sum(axis=i, keepdims=True)

    return grad


# 4. ADDITION

def add(a, b):
    a, b = as_tensor(a), as_tensor(b)
    out = tensor(a["data"] + b["data"], (a, b))

    def backward_fn():
        a["grad"] += unbroadcast(out["grad"], a["data"].shape)
        b["grad"] += unbroadcast(out["grad"], b["data"].shape)

    out["backward_fn"] = backward_fn
    return out


# 5. ELEMENT-WISE MULTIPLICATION

def multiply(a, b):
    a, b = as_tensor(a), as_tensor(b)
    out = tensor(a["data"] * b["data"], (a, b))

    def backward_fn():
        a["grad"] += unbroadcast(out["grad"] * b["data"], a["data"].shape)
        b["grad"] += unbroadcast(out["grad"] * a["data"], b["data"].shape)

    out["backward_fn"] = backward_fn
    return out


# 6. MATRIX MULTIPLICATION (2D)

def matmul(a, b):
    a, b = as_tensor(a), as_tensor(b)
    out = tensor(a["data"] @ b["data"], (a, b))

    def backward_fn():
        a["grad"] += out["grad"] @ b["data"].T
        b["grad"] += a["data"].T @ out["grad"]

    out["backward_fn"] = backward_fn
    return out


# 7. SUM

def sum_tensor(a):
    a = as_tensor(a)
    out = tensor(np.array(a["data"].sum()), (a,))

    def backward_fn():
        a["grad"] += np.ones_like(a["data"]) * out["grad"]

    out["backward_fn"] = backward_fn
    return out


# 8. TOPOLOGICAL ORDER

def topological_order(root):
    order, visited = [], set()

    def build(node):
        if id(node) in visited:
            return

        visited.add(id(node))

        for parent in node["parents"]:
            build(parent)

        order.append(node)

    build(root)
    return order


# 9. BACKWARD PROPAGATION

def backward(root):
    order = topological_order(root)

    for node in order:
        node["grad"].fill(0)

    root["grad"] = np.ones_like(root["data"])

    for node in reversed(order):
        if node["backward_fn"] is not None:
            node["backward_fn"]()


# 10. GRADIENT CHECK

def gradcheck(fn, x, eps=1e-5, tol=1e-4):
    x = np.asarray(x, dtype=float)

    loss, x_tensor = fn(x)
    backward(loss)
    analytical = x_tensor["grad"].copy()

    numerical = np.zeros_like(x)

    for i in range(x.size):
        plus, minus = x.copy(), x.copy()
        plus.flat[i] += eps
        minus.flat[i] -= eps

        numerical.flat[i] = (
            fn(plus)[0]["data"].item() -
            fn(minus)[0]["data"].item()
        ) / (2 * eps)

    return np.allclose(analytical, numerical, atol=tol, rtol=tol)


# 11. GRADIENT CHECK EXAMPLE

def square_loss(v):
    x = tensor(v)
    loss = sum_tensor(multiply(x, x))
    return loss, x


# 12. TESTING

if __name__ == "__main__":

    a = tensor([2, 3, 4])
    b = tensor([5, 6, 7])

    loss = sum_tensor(add(a, b))
    backward(loss)

    print("Loss:", loss["data"])
    print("A gradient:", a["grad"])
    print("B gradient:", b["grad"])

    x = tensor([[1, 2], [3, 4]])
    y = tensor([[5, 6], [7, 8]])

    output = matmul(x, y)
    matrix_loss = sum_tensor(output)

    backward(matrix_loss)

    print("Matrix output:", output["data"])
    print("Matrix A gradient:", x["grad"])
    print("Matrix B gradient:", y["grad"])

    print("Gradient check:", gradcheck(square_loss, [2, 3]))