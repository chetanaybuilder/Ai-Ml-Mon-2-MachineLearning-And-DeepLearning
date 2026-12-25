# Compare weight scales through five ReLU layers.
import numpy as np
# A fixed seed makes the experiment reproducible.
rng = np.random.default_rng(42)
# Compare deliberately small/large scales with Xavier and He scales.
modes = {"too_small": 0.01, "too_large": 1.0, "Xavier": np.sqrt(1 / 64), "He": np.sqrt(2 / 64)}
for name, std in modes.items():
    # Start each experiment with standard-normal activations.
    x = rng.normal(0, 1, (128, 64))
    stds = []
    dead = []
    for _ in range(5):
        W = rng.normal(0, std, (64, 64))
        x = np.maximum(0, x @ W)
        # Track activation spread and the fraction zeroed by ReLU.
        stds.append(round(float(x.std()), 4))
        dead.append(round(float(np.mean(x == 0)), 4))
    print(f"{name:10} std={stds} dead={dead}")