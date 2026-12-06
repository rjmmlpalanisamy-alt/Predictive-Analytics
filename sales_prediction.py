
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

# Load dataset
df = pd.read_csv("dataset/sales_data.csv")

# Prepare data
X = df[["Month"]]
y = df["Sales"]

# Split historical data
X_train = X.iloc[:19]
X_test = X.iloc[19:]
y_train = y.iloc[:19]
y_test = y.iloc[19:]

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Evaluate model
predictions = model.predict(X_test)

print("Mean Absolute Error:", mean_absolute_error(y_test, predictions))
print("R2 Score:", r2_score(y_test, predictions))

# Predict next 6 months
future = pd.DataFrame({"Month": range(25, 31)})
future["Predicted_Sales"] = model.predict(future[["Month"]])

print("\nFuture Sales Prediction:")
print(future)

# Save predictions
future.to_csv("output/future_sales.csv", index=False)

# Visualize results
plt.plot(X, y, label="Actual Sales", marker="o")
plt.plot(X_test, predictions, label="Test Prediction", marker="x")
plt.plot(future["Month"], future["Predicted_Sales"], label="Future Forecast", marker="s")

plt.xlabel("Month")
plt.ylabel("Sales")
plt.title("Sales Prediction and Forecast")
plt.legend()
plt.savefig("output/sales_forecast.png")
plt.show()

print("\nPredictive Analytics Completed!")
