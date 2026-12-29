
import pandas as pd
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# Load dataset
DATASET_PATH = "dataset/hand_landmarks.csv"

data = pd.read_csv(DATASET_PATH)

print("Dataset loaded successfully!")
print("Dataset shape:", data.shape)

# Check samples per alphabet
print("\nSamples per alphabet:")
print(data["label"].value_counts().sort_index())

# Separate features and labels
X = data.drop("label", axis=1)
y = data["label"]

# Check missing values
if X.isnull().values.any():
    print("Missing values found!")
    X = X.fillna(0)

# Check if enough samples exist
if y.nunique() < 2:
    raise ValueError("Collect at least 2 different alphabet signs.")

if y.value_counts().min() < 2:
    raise ValueError("Each alphabet needs at least 2 samples.")

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))

# Create Random Forest model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

# Train model
print("\nTraining started...")
model.fit(X_train, y_train)

# Predict
predictions = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, predictions)

print("\nModel training completed!")
print("Model Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")
print(classification_report(
    y_test,
    predictions,
    zero_division=0
))

# Save model
os.makedirs("models", exist_ok=True)

joblib.dump(model, "models/sign_model.pkl")

print("\nModel saved successfully!")
print("Location: models/sign_model.pkl")
