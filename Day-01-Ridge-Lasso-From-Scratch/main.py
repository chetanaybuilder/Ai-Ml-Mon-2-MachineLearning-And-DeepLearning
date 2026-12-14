# Importing required libraries
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge, Lasso
import matplotlib.pyplot as plt


#creating a dataset
x = np.array([[1,2],[2,1],[3,4],[4,2],[5,5],[6,3]])
y = np.array([5,4,11,9,14,13])

#creating different alpha values for ridge and lasso
alpha_values = [0, 1, 8, 10, 100]

#creating two empty lists
ridge_coefs = []
lasso_coefs = []

#training both ridge and lasso models
for alpha in alpha_values:
    ridge = Ridge(alpha=alpha)
    ridge.fit(x,y)
    ridge_coefs.append(ridge.coef_)

    lasso = Lasso(alpha=alpha)
    lasso.fit(x,y)
    lasso_coefs.append(lasso.coef_)

#converting the lists to numpy arrays
ridge_path = np.array(ridge_coefs)
lasso_path = np.array(lasso_coefs)

# Plot each model separately so the coefficient paths are easy to compare.
feature_names = ["Feature 1", "Feature 2"]
feature_colors = ["#2563eb", "#16a34a"]
fig, axes = plt.subplots(1, 2, figsize=(12, 5.5), sharey=True)
fig.suptitle("Ridge and Lasso Coefficient Paths", fontsize=16, fontweight="bold")

for ax, coefficients, model_name in zip(
    axes,
    (ridge_path, lasso_path),
    ("Ridge", "Lasso"),
):
    for feature_index, feature_name in enumerate(feature_names):
        ax.plot(
            alpha_values,
            coefficients[:, feature_index],
            marker="o",
            linewidth=2,
            markersize=6,
            label=feature_name,
            color=feature_colors[feature_index],
            alpha=0.9,
        )

    ax.set_xscale("symlog", linthresh=1)
    ax.set_title(model_name, fontsize=12, fontweight="bold")
    ax.set_xlabel("Regularization strength (alpha)")
    ax.grid(True, which="both", linestyle="--", linewidth=0.7, alpha=0.4)
    ax.axhline(0, color="#64748b", linewidth=0.8, alpha=0.7)
    ax.legend(frameon=False, loc="best")

axes[0].set_ylabel("Coefficient value")
fig.tight_layout()

output_dir = Path(__file__).resolve().parent / "result"
output_dir.mkdir(parents=True, exist_ok=True)
output_path = output_dir / "ridge_lasso_coefficient_paths.png"
fig.savefig(output_path, dpi=300, bbox_inches="tight")
print("Plot saved to:", output_path)
plt.close(fig)