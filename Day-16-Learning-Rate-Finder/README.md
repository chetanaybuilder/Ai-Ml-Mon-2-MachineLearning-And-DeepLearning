# Day 16 - Learning Rate Finder

A small, runnable PyTorch experiment that trains a multilayer perceptron on
synthetic data following the linear relationship `y = 2x + 1`, with added
random noise. During training, the learning rate increases geometrically from
`1e-4` to `1.0`.

## Concepts covered

- Generating synthetic tensors directly on the selected device.
- Defining a multilayer perceptron with `nn.Sequential`.
- Training with mean squared error and the AdamW optimizer.
- Recording learning-rate/loss pairs to inspect the sweep.
- Stopping early if the loss becomes non-finite or exceeds `100`.
- Selecting CUDA when the installed PyTorch build supports it, otherwise
  falling back to the CPU.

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

The learning-rate/loss pairs are held in the `results` list for the duration of
the run. The script does not require an external dataset or other files.

## Device selection

The script uses CUDA when it is available to the installed PyTorch build and
the system has compatible CUDA support; otherwise, it runs on the CPU. A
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
