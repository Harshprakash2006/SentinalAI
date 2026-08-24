import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score


# Load data
data = pd.read_csv("data/cicids2017.csv")

# Clean column names
data.columns = data.columns.str.strip()

# Clean invalid values
data = data.replace([float("inf"), float("-inf")], pd.NA)
data = data.dropna()

# Convert labels
data["Label"] = data["Label"].map({
    "BENIGN": "normal",
    "PortScan": "attack"
})

data = data.dropna(subset=["Label"])

# Features and target
X = data.drop("Label", axis=1)
y = data["Label"]

# Keep numerical features
X = X.select_dtypes(include=["number"])

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# Models
models = {
    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    ),

    "Logistic Regression": LogisticRegression(
        max_iter=1000
    )
}


# Train and compare
for name, model in models.items():

    print("\n==============================")
    print(name)
    print("==============================")

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    print("Accuracy :", accuracy_score(y_test, predictions))
    print("Precision:", precision_score(y_test, predictions, pos_label="attack"))
    print("Recall   :", recall_score(y_test, predictions, pos_label="attack"))
    print("F1 Score :", f1_score(y_test, predictions, pos_label="attack"))