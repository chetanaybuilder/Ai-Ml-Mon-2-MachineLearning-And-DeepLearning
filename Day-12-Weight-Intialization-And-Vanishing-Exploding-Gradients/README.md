# Weight Initialization and Vanishing/Exploding Activations

A small, reproducible NumPy experiment demonstrating how weight scale affects
activation magnitudes across a five-layer ReLU network.

## What it compares

The script tests four weight standard deviations for 64-by-64 weight matrices:

- `too_small` (`0.01`)
- `too_large` (`1.0`)
- `Xavier` (`sqrt(1 / 64)`)
- `He` (`sqrt(2 / 64)`)

For each strategy, it starts with 128 samples of 64 standard-normal features,
applies five randomly initialized linear layers followed by ReLU, and prints
the activation standard deviation and fraction of zero activations per layer.
The random generator uses a fixed seed so results are repeatable. The output
illustrates how small scales can diminish activations, large scales can
amplify them, and initialization choices affect signal propagation.

## Requirements

- Python 3.8 or newer
- NumPy (see [req.txt](req.txt))

## Run

```powershell
python -m pip install -r req.txt
python main.py
```

Each output row reports one initialization strategy, followed by the
five-layer standard-deviation and zero-activation measurements.
