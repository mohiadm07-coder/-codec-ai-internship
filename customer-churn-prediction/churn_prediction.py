import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split

sample_data = {
    "tenure_months": [1, 24, 3, 36, 2, 18, 5, 48, 4, 30, 6, 20],
    "monthly_charges": [85.0, 45.0, 90.0, 40.0, 78.5, 55.0, 82.0, 38.0, 88.0, 50.0, 75.0, 48.0],
    "contract_type": [
        "Month-to-month", "Two year", "Month-to-month", "One year",
        "Month-to-month", "One year", "Month-to-month", "Two year",
        "Month-to-month", "One year", "Month-to-month", "One year"
    ],
    "churn": [1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0]
}

try:
    df = pd.read_csv("churn.csv")
    df = df.dropna()
except FileNotFoundError:
    print("churn.csv not found yet — running with built-in sample data.")
    df = pd.DataFrame(sample_data)

target_col = "churn" if "churn" in df.columns else "Churn"
y = df[target_col].astype(str).str.lower().str.strip().map({"1": 1, "0": 0, "yes": 1, "no": 0})
if y.isna().any():
    y = df[target_col]

X = pd.get_dummies(df.drop(columns=[target_col]), drop_first=True)
valid_idx = y.notna()
X, y = X[valid_idx], y[valid_idx]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

predictions = model.predict(X_test)
print(f"Accuracy: {accuracy_score(y_test, predictions):.2f}")
print("\nClassification Report:")
print(classification_report(y_test, predictions))