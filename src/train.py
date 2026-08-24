import pandas as pd
import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import classification_report, confusion_matrix


# 1. Load dataset
data = pd.read_csv("data/network_data.csv")

# 2. Select features
features = [
    "packet_rate",
    "packet_size",
    "failed_logins",
    "connection_count"
]

X = data[features]
y = data["label"]


# 3. Create model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)


# 4. Cross-validation
cv = StratifiedKFold(
    n_splits=3,
    shuffle=True,
    random_state=42
)

scores = cross_val_score(
    model,
    X,
    y,
    cv=cv,
    scoring="accuracy"
)

print("Cross-validation scores:", scores)
print("Mean CV accuracy:", scores.mean())


# 5. Train final model on all available data
model.fit(X, y)


# 6. Save model
joblib.dump(model, "models/sentinel_model.pkl")

print("Model saved successfully!")


# 7. Show confusion matrix on training data
predictions = model.predict(X)

print("\nConfusion Matrix:")
print(confusion_matrix(y, predictions))

print("\nClassification Report:")
print(classification_report(y, predictions))