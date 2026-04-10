import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
import pickle

# Load data
data = pd.read_csv("customer_churn.csv")

# Features and target
X = data[['Tenure', 'MonthlyCharges', 'ContractType']]
y = data['Churn']

# Split into training and testing
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train model
model = LogisticRegression()
model.fit(X_train, y_train)

# Evaluate
y_pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

# Save model
pickle.dump(model, open("churn_model.pkl", "wb"))
print("Model trained and saved successfully!")