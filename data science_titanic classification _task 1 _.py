import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# Load dataset from local storage (downloaded manually)
data = pd.read_csv("https://drive.google.com/uc?export=download&id=1hc5mqZ3rBeJCTk0OEHjKGEf_U-41BZ4M")

# Basic info
print(data.head())
print(data.info())
print(data.describe())
print(data.isnull().sum())

# Data cleaning
data = data.drop(["Name", "Ticket", "Cabin"], axis=1)
data = data.assign(
    Age=data["Age"].fillna(data["Age"].median()),
    Embarked=data["Embarked"].fillna(data["Embarked"].mode()[0])
)

# Convert categorical columns
data["Sex"] = data["Sex"].map({"male": 0, "female": 1})
data["Embarked"] = data["Embarked"].map({"C": 0, "Q": 1, "S": 2})

# Split data
X = data.drop("Survived", axis=1)
y = data["Survived"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train model
model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print("Accuracy:", accuracy)

# Save predictions
predictions = pd.DataFrame({
    "Actual": y_test.values,
    "Predicted": y_pred
})
predictions.to_csv("/storage/emulated/0/Download/titanic_predictions.csv", index=False)
print("Predictions saved to Downloads folder.")