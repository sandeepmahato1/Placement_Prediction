import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score
from xgboost import XGBClassifier
import pickle
import os

CSV_PATH = "placement.csv"

print("Loading dataset:", CSV_PATH)
df = pd.read_csv(CSV_PATH)

# Drop missing values
df = df.dropna()

# Ensure target column exists
if "PlacementStatus" not in df.columns:
    raise ValueError("CSV must contain a 'PlacementStatus' column")

# Drop StudentID (not useful for prediction)
df = df.drop(["StudentID"], axis=1)

# Encode categorical columns
le = LabelEncoder()
for col in df.columns:
    if df[col].dtype == object:
        df[col] = le.fit_transform(df[col].astype(str))

# Features and target
X = df.drop("PlacementStatus", axis=1)
y = df["PlacementStatus"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Scaling
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# -----------------------
# XGBoost + Hyperparameter Tuning
# -----------------------
model = XGBClassifier(use_label_encoder=False, eval_metric='logloss')

params = {
    "n_estimators": [50, 100, 200, 300],
    "learning_rate": [0.01, 0.05, 0.1, 0.2],
    "max_depth": [3, 4, 5, 6, 7],
    "subsample": [0.7, 0.8, 0.9, 1.0],
    "colsample_bytree": [0.6, 0.7, 0.8, 1.0]
}

search = RandomizedSearchCV(
    model,
    param_distributions=params,
    n_iter=20,
    scoring='accuracy',
    cv=3,
    verbose=1,
    random_state=42,
    n_jobs=-1
)

print("\nTuning XGBoost parameters... This may take 1–2 minutes.")
search.fit(X_train, y_train)

best_model = search.best_estimator_
print("\nBest XGBoost parameters:", search.best_params_)

# Evaluate
preds = best_model.predict(X_test)
acc = accuracy_score(y_test, preds)
print(f"\n🎉 Improved Validation Accuracy: {acc:.4f}")

# -----------------------
# Save model & scaler
# -----------------------
os.makedirs("placement_app/model", exist_ok=True)

model_path = "placement_app/model/placement_model.pkl"
scaler_path = "placement_app/model/scaler.pkl"

pickle.dump(best_model, open(model_path, "wb"))
pickle.dump(scaler, open(scaler_path, "wb"))

print("\nSaved model to:", model_path)
print("Saved scaler to:", scaler_path)
