from pathlib import Path

# importing required libraries
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.tree import DecisionTreeClassifier

import matplotlib.pyplot as plt
from sklearn.tree import plot_tree

# dataset
X = [
    [1,1],
    [1,0],
    [0,1],
    [0,0],
    [1,1],
    [0,0]
]


y = [1,1,0,0,1,0]

# split dataset
X_train , X_test,Y_train,Y_test = train_test_split(X,y,test_size=0.2,random_state=42)



# creating the model
model = DecisionTreeClassifier(criterion="gini", max_depth=3, random_state=42)


# train model
model.fit(X_train,Y_train)


# predictions
prediction = model.predict(X_test)


# evaluate model
print("prediction:",prediction)
print("Actual:",Y_test)
print("Accuracy:",accuracy_score(Y_test,prediction))

# Save a readable visualization in the results directory.
results_dir = Path(__file__).resolve().parent / "results"
results_dir.mkdir(parents=True, exist_ok=True)
plot_path = results_dir / "decision_tree.png"

# Create a polished tree plot and save it without requiring a display.
fig, ax = plt.subplots(figsize=(12, 7))
plot_tree(
    model,
    feature_names=["Weather", "Humidity"],
    class_names=["Don't buy", "Buy"],
    filled=True,
    rounded=True,
    proportion=True,
    impurity=False,
    fontsize=10,
    ax=ax,
)
ax.set_title("Decision Tree Classifier", fontsize=16, fontweight="bold", pad=18)
fig.tight_layout()
fig.savefig(plot_path, dpi=200, bbox_inches="tight")
plt.close(fig)

print(f"Decision tree plot saved to: {plot_path}")