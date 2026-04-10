import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# Load dataset
data = pd.read_csv("customer_churn.csv")

# Clean column names
data.columns = data.columns.str.strip().str.replace(" ", "_")

# Check columns
print(data.columns)

# Convert categorical column (use correct name!)
data['Contract'] = data['Contract'].astype('category').cat.codes

# Heatmap (numeric only)
numeric_data = data.select_dtypes(include=['number'])

plt.figure(figsize=(10,6))
sns.heatmap(numeric_data.corr(), annot=True, cmap="coolwarm")
plt.show()

# Save cleaned data
data.to_csv("cleaned_data.csv", index=False)