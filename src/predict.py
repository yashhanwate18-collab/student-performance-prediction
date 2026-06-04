import pandas as pd
import joblib

# Load model
model = joblib.load("models/student_model.pkl")

print("\nStudent Performance Prediction\n")

study_hours = float(input("Enter Study Hours: "))
attendance = float(input("Enter Attendance (%): "))
previous_score = float(input("Enter Previous Score: "))

student_data = pd.DataFrame({
    "StudyHours": [study_hours],
    "Attendance": [attendance],
    "PreviousScore": [previous_score]
})

prediction = model.predict(student_data)

if prediction[0] == 1:
    print("\nPrediction: PASS ")
else:
    print("\nPrediction: FAIL ")