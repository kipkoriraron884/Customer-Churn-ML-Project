import pickle
import numpy as np

# Load the trained model
model = pickle.load(open("churn_model.pkl", "rb"))

print("=== Customer Churn Prediction System ===")

# Input customer data
tenure = int(input("Enter customer tenure (months): "))
monthly = float(input("Enter monthly charges: "))
contract = int(input("Contract type (0=Month-to-month, 1=Long contract): "))

# Prepare data
customer_data = np.array([[tenure, monthly, contract]])

# Make prediction
prediction = model.predict(customer_data)

if prediction[0] == 1:
    print("Customer is likely to CHURN")
else:
    print("Customer will STAY")