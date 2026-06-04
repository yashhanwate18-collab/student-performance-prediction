import os
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

base_dir = os.path.dirname(os.path.dirname(__file__))

csv_path = os.path.join(base_dir, "data", "students.csv")

df = pd.read_csv(csv_path)

df["Result"] = df["Result"].map({
    "Fail": 0,
    "Pass": 1
})

X = df[["StudyHours", "Attendance", "PreviousScore"]]
y = df["Result"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = DecisionTreeClassifier()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))

model_path = os.path.join(base_dir, "models", "student_model.pkl")

joblib.dump(model, model_path)

print("Model Saved Successfully")