# 1. Import libraries
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, r2_score

# 2. Create dataset
X = np.array([
    [500],
    [700],
    [900],
    [1100],
    [1300],
    [1500]
])

y = np.array([30, 40, 50, 60, 70, 80])

# 3. Create the model
model = GradientBoostingRegressor(
    n_estimators=5,
    learning_rate=0.1,
    max_depth=1,
    random_state=42
)

# 4. Train the model
model.fit(X, y)

# 5. Make predictions
predictions = model.predict(X)

# 6. Evaluate the model
mse = mean_squared_error(y, predictions)
r2 = r2_score(y, predictions)

# 7. Print results
print("Actual prices:", y)
print("Predicted prices:", predictions)
print("Mean Squared Error:", mse)
print("R2 Score:", r2)

# 8. Predict a new house price
new_house = np.array([[1000]])

new_prediction = model.predict(new_house)

print("Predicted price for 1000 sq ft:", new_prediction[0])