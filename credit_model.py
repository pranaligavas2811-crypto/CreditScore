
# CREDIT SCORING MODEL

# 1. Import Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report
)

# 2. Load Dataset
folder = os.path.dirname(os.path.abspath(__file__))

csv_path = r"C:\Users\User\Downloads\credit.csv\german_credit_data.csv"

data = pd.read_csv(csv_path)

print("Dataset Loaded Successfully!")
print(data.head())

# 3. Dataset Information
print("\nDataset Information:")
print(data.info())

# 4. Handle Missing Values
data = data.dropna().reset_index(drop=True)

# 5. Create Risk Column if Missing
# NOTE: This is a demonstration label, NOT genuine credit-risk data.
if "Risk" not in data.columns:
    median_amount = data["Credit amount"].median()

    data["Risk"] = np.where(
        data["Credit amount"] > median_amount,
        "bad",
        "good"
    )

print("\nRisk Column Created:")
print(data["Risk"].value_counts())

# 6. Separate Input and Output
y = data["Risk"].map({"good": 1, "bad": 0})

X = data.drop("Risk", axis=1)

# Remove unnecessary index column
X = X.drop(columns=["Unnamed: 0"], errors="ignore")

# 7. Convert Categorical Data into Numbers
X = pd.get_dummies(X, drop_first=True)

# 8. Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 9. Create Random Forest Model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

# 10. Train Model
model.fit(X_train, y_train)

print("\nModel Training Completed!")

# 11. Make Predictions
y_pred = model.predict(X_test)

print("\nPredictions:")
print(y_pred)

# 12. Model Evaluation
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, zero_division=0)
recall = recall_score(y_test, y_pred, zero_division=0)
f1 = f1_score(y_test, y_pred, zero_division=0)

print("\nModel Evaluation")
print("Accuracy:", accuracy)
print("Precision:", precision)
print("Recall:", recall)
print("F1 Score:", f1)

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# 13. Confusion Matrix
cm = confusion_matrix(y_test, y_pred)

sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.title("Credit Scoring Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

# 14. Accuracy Graph
metrics = ["Accuracy", "Precision", "Recall", "F1 Score"]
values = [accuracy, precision, recall, f1]

plt.bar(metrics, values)
plt.title("Model Performance")
plt.ylabel("Score")
plt.ylim(0, 1)
plt.show()

# 15. Predict New Customer
print("\nNew Customer Prediction")

new_customer = X.iloc[[0]]
prediction = model.predict(new_customer)

if prediction[0] == 1:
    print("Credit Category: Good")
else:
    print("Credit Category: Bad")

print("\nProject Completed Successfully!")
