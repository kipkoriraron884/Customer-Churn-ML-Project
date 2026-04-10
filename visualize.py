import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

data = pd.read_csv("customer_churn.csv")

# Churn distribution
sns.countplot(x='Churn', data=data)
plt.title("Customer Churn Distribution")
plt.show()

# Churn by contract type
sns.countplot(x='ContractType', hue='Churn', data=data)
plt.title("Churn by Contract Type")
plt.show()

# Monthly charges vs Churn
sns.boxplot(x='Churn', y='MonthlyCharges', data=data)
plt.title("Monthly Charges vs Churn")
plt.show()