# Day 09 - Tensor Autograd Engine

A small, educational reverse-mode automatic differentiation engine built with
NumPy. Unlike the scalar engine in Day 08, this implementation stores values
and gradients as arrays, supports broadcasting in element-wise operations,
and includes two-dimensional matrix multiplication.

## Features

- Tensor nodes containing array data, accumulated gradients, parent nodes, and
  a backward function.
- Element-wise addition and multiplication with broadcast-aware gradient
  reduction.
- Two-dimensional matrix multiplication.
- Sum reduction, topological graph ordering, and reverse-mode backpropagation.
- A finite-difference gradient checker to compare analytical and numerical
  gradients.

## Requirements

- Python 3.8 or newer
- NumPy (listed in `requirements.txt`)

## Setup

From this directory, install the dependency:

```bash
python -m pip install -r requirements.txt
```

## Run

```bash
python main.py
```

The script runs addition, matrix multiplication, and a gradient-check example.
Expected final line:

```text
Gradient check: True
```

## Basic usage

`main.py` exposes the engine operations as functions. A tensor is represented
by a dictionary containing its `data` and `grad` arrays:

```python
from main import backward, multiply, sum_tensor, tensor

x = tensor([2.0, 3.0])
loss = sum_tensor(multiply(x, x))
backward(loss)

print(loss["data"])  # 13.0
print(x["grad"])     # [4. 6.]
```

`backward(root)` clears gradients in the graph, seeds the root gradient with
ones, then propagates gradients from the output back through its parents.

## Project structure

```text
.
|-- main.py
|-- README.md
`-- requirements.txt
```

## Scope and limitations

This is a learning project, not a production-ready tensor library. Matrix
multiplication currently assumes two-dimensional arrays. The implementation
provides addition, element-wise multiplication, matrix multiplication, and
sum reduction; it does not include optimizers, neural-network layers, or
general-purpose tensor indexing. The gradient checker is designed for scalar
loss outputs.
