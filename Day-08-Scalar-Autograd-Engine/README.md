# Scalar Autograd Engine

A compact, dependency-free demonstration of scalar automatic differentiation.
The script builds a small computational graph, evaluates it with forward
propagation, and computes gradients with reverse-mode backpropagation.

## What it demonstrates

- Creating graph nodes for input values and intermediate results.
- Connecting nodes with addition and multiplication operations.
- Evaluating a graph recursively during the forward pass.
- Applying the chain rule during the backward pass and accumulating gradients.

The included example evaluates:

```text
z = (a + b) * c
```

with `a = 3`, `b = 2`, and `c = 4`. It produces `z = 20` and gradients
`dz/da = 4`, `dz/db = 4`, and `dz/dc = 5`.

## Requirements

- Python 3.8 or newer
- No third-party packages

The `requirements.txt` file is included for consistent setup; no external
packages need to be installed.

## Run

From this directory:

```bash
python main.py
```

The program prints the forward result followed by each graph node's value and
gradient.

## Project structure

```text
.
|-- main.py
|-- README.md
`-- requirements.txt
```

## Scope

This is an instructional implementation, not a general-purpose autograd
library. It currently demonstrates two-input `add` and `multiply` operations
on the graph assembled in `main.py`; it does not provide tensor support,
broadcasting, or a general graph scheduler.
