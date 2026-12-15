#importing required libraries
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt


#fruit dataset
X = np.array([
    [1,2],
    [2,3],
    [3,2],
    [6,7],
    [7,8],
    [8,7]
])

Y = np.array([
    "Apple", "Apple","Apple",
    "Orange","Orange","Orange"
])


#new fruit
New_fruit = np.array([2,2])


#calculate distance
Distances = np.sqrt(np.sum((X - New_fruit)**2 , axis=1))


#find 3 nearest fruit
nearest = np.argsort(Distances)[:3]

#predict
labels,count = np.unique(Y[nearest],return_counts=True)
prediction = labels[np.argmax(count)]

#visualize
for fruit in np.unique(Y):
    plt.scatter(X[Y == fruit, 0], X[Y == fruit, 1], label=fruit)

plt.scatter(New_fruit[0], New_fruit[1], color="black", marker="*", label="New fruit")
plt.title(f"Fruit Classification: {prediction}")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.legend()
plt.grid(alpha=0.25)
plt.tight_layout()

result_dir = Path(__file__).resolve().parent / "result"
result_dir.mkdir(exist_ok=True)
plt.savefig(result_dir / "fruit_classification.png", dpi=150)
plt.close()
