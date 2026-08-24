import pandas as pd
import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix


# Load real CIC-IDS2017 dataset
data = pd.read_csv("data/cicids2017.csv")

print("Original shape:", data.shape)


# Remove spaces from column names
data.columns = data.columns.str.strip()


# Remove infinite and missing values
data = data.replace([float("inf"), float("-inf")], pd.NA)
data = data.dropna()


# Convert labels
data["Label"] = data["Label"].map({
    "BENIGN": "normal",
    "PortScan": "attack"
})


# Remove rows with unknown labels
data = data.dropna(subset=["Label"])


# Separate features and target
X = data.drop("Label", axis=1)
y = data["Label"]


# Keep only numerical features
X = X.select_dtypes(include=["number"])


print("Cleaned shape:", X.shape)

print("\nClass distribution:")
print(y.value_counts())


# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# Create model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)


# Train
print("\nTraining model...")

model.fit(X_train, y_train)


# Test
predictions = model.predict(X_test)


# Evaluation
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, predictions))

print("\nClassification Report:")
print(classification_report(y_test, predictions))


# Save model
# Save model and feature names
model_package = {
    "model": model,
    "features": X.columns.tolist()
}

joblib.dump(
    model_package,
    "models/sentinel_real_model.pkl"
)

print("\nReal-data model and feature list saved successfully!")
print("\nReal-data model saved successfully!")
# Show the most important features
importance = pd.Series(
    model.feature_importances_,
    index=X.columns
)

importance = importance.sort_values(ascending=False)

print("\nTop 15 Important Features:")
print(importance.head(15))