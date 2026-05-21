import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split


def format_price(value):
    return f"Rs. {value:,.0f}"


# Manual dataset: square footage, bedrooms, bathrooms, and house price in INR.
data = {
    "Square_Footage": [
        850, 1200, 1500, 1800, 2000, 2200, 2500, 3000, 3500, 4000,
        1100, 1350, 1650, 2100, 2800, 950, 1050, 1750, 2300, 3200,
    ],
    "Bedrooms": [1, 2, 2, 3, 3, 3, 4, 4, 5, 5, 2, 2, 3, 3, 4, 1, 2, 3, 4, 5],
    "Bathrooms": [1, 1, 2, 2, 2, 3, 3, 4, 4, 5, 1, 2, 2, 3, 3, 1, 1, 2, 3, 4],
    "Price_INR": [
        2500000, 3800000, 5200000, 6800000, 7500000, 8900000, 10500000,
        14000000, 18000000, 24000000, 3200000, 4500000, 6000000,
        8200000, 12000000, 2800000, 3500000, 6500000, 9500000, 16000000,
    ],
}

df = pd.DataFrame(data)

print("=" * 70)
print("HOUSE PRICE PREDICTION USING LINEAR REGRESSION")
print("=" * 70)

print("\nManual Dataset:")
display_df = df.copy()
display_df["Price_INR"] = display_df["Price_INR"].apply(format_price)
print(display_df.to_string(index=False))

features = ["Square_Footage", "Bedrooms", "Bathrooms"]
target = "Price_INR"

X = df[features]
y = df[target]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
)

model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("\nModel Coefficients:")
for feature, coefficient in zip(features, model.coef_):
    print(f"{feature:16}: {format_price(coefficient)}")
print(f"{'Intercept':16}: {format_price(model.intercept_)}")

print("\nActual vs Predicted Prices:")
results = X_test.copy()
results["Actual_Price"] = y_test.values
results["Predicted_Price"] = y_pred
results["Difference"] = results["Predicted_Price"] - results["Actual_Price"]

for _, row in results.iterrows():
    print(
        f"{int(row['Square_Footage']):4} sq.ft, "
        f"{int(row['Bedrooms'])} bed, "
        f"{int(row['Bathrooms'])} bath | "
        f"Actual: {format_price(row['Actual_Price'])} | "
        f"Predicted: {format_price(row['Predicted_Price'])} | "
        f"Diff: {format_price(row['Difference'])}"
    )

mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print("\nModel Performance:")
print(f"Mean Absolute Error : {format_price(mae)}")
print(f"Root Mean Sq. Error : {format_price(rmse)}")
print(f"R2 Score            : {r2:.4f}")

sample_houses = pd.DataFrame(
    {
        "Square_Footage": [1000, 2000, 3500],
        "Bedrooms": [2, 3, 5],
        "Bathrooms": [1, 2, 4],
    }
)

sample_predictions = model.predict(sample_houses)

print("\nSample House Predictions:")
for index, row in sample_houses.iterrows():
    print(
        f"{int(row['Square_Footage']):4} sq.ft, "
        f"{int(row['Bedrooms'])} bed, "
        f"{int(row['Bathrooms'])} bath -> "
        f"{format_price(sample_predictions[index])}"
    )

print("\nTask completed successfully.")
