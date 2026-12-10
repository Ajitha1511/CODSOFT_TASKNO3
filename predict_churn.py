
import pandas as pd
import joblib

model = joblib.load("outputs/best_churn_model.pkl")

customer = pd.DataFrame([{
    "CreditScore": 650,
    "Geography": "France",
    "Gender": "Male",
    "Age": 35,
    "Tenure": 5,
    "Balance": 50000,
    "NumOfProducts": 2,
    "HasCrCard": 1,
    "IsActiveMember": 1,
    "EstimatedSalary": 75000
}])

prediction = model.predict(customer)[0]
probability = model.predict_proba(customer)[0][1]

print("CUSTOMER CHURN PREDICTION")
print("------------------------")

if prediction == 1:
    print("Prediction: Customer may leave")
else:
    print("Prediction: Customer may stay")

print("Churn probability:", round(probability * 100, 2), "%")
