# Day 10 - MLP Classifier

A compact, educational multiclass classifier built from scratch with NumPy. It
trains a small feed-forward neural network to learn the XOR classification
problem using forward propagation, softmax cross-entropy, and backpropagation.

## Features

- Two-input, two-class XOR dataset.
- One hidden layer with 8 ReLU units.
- Softmax output with cross-entropy loss.
- Manually implemented backpropagation and gradient-descent updates.
- Reproducible weight initialization using a fixed random seed.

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

The script trains for 3,000 epochs and prints its predictions, the expected
labels, the final training loss, and training accuracy. With the included
initialization and dataset, the predictions are:

```text
Predictions: [0 1 1 0]
Actual:      [0 1 1 0]
Accuracy:    100.0 %
```

The XOR example is intentionally small and is meant to demonstrate the core
mechanics of a neural-network classifier; it is not a general-purpose training
framework.

## Project structure

```text
.
|-- main.py
|-- README.md
`-- requirements.txt
```
