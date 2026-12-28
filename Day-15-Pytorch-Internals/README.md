# Day 15 - PyTorch Internals

A small, runnable introduction to building and training a model with PyTorch.
The script learns the synthetic linear relationship `y = 2x + 1` using a
single `nn.Linear` layer.

## Concepts covered

- Creating tensors and reshaping data into feature and target columns.
- Wrapping tensors in a `TensorDataset` and loading shuffled mini-batches with
  `DataLoader`.
- Defining a model with `nn.Linear`, a mean squared error loss, and SGD.
- Training with the standard zero-grad, forward-pass, loss, backward-pass, and
  optimizer-step sequence.
- Selecting CUDA when available and otherwise falling back to the CPU.
- Switching between training and evaluation modes and disabling gradient
  tracking during evaluation.

## Requirements

- Python 3.10 or newer
- PyTorch 2.16 or newer

Install the dependency listed in [`req.txt`](req.txt).

## Setup and run

From this project directory in PowerShell:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r req.txt
python main.py
```

The script prints the model's prediction for `x = 5` after each epoch. As
training progresses, it should approach `11`, the target value from
`y = 2x + 1`. Exact intermediate values vary because the model starts with
randomly initialized parameters and the data loader shuffles each epoch.

## Device selection

The script uses CUDA when it is available to the installed PyTorch build and
the system has compatible CUDA support; otherwise it runs on the CPU. A
standard package installation may provide a CPU build. For a CUDA-enabled
installation, follow the instructions for the relevant system at
[pytorch.org](https://pytorch.org/get-started/locally/).

## Project structure

```text
.
|-- main.py
|-- README.md
`-- req.txt
```

This is a learning exercise using a small synthetic dataset, not a general
training framework or a real-world predictive model.
