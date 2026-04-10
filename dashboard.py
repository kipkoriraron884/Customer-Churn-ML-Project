import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
import os
import sqlite3
from datetime import datetime

st.markdown(
    """
    <style>
    .stApp {
        background-color: #0f172a;
        color: white;
    }

    /* Make input labels visible */
    label {
        color: white !important;
    }

    /* Make text inside input boxes visible */
    .stNumberInput input {
        color: black !important;
        background-color: white !important;
    }

    /* Make button visible */
    .stButton > button {
        background-color: #2563eb !important;
        color: white !important;
        font-weight: bold;
        border-radius: 8px;
    }

    .stButton > button:hover {
        background-color: #1d4ed8 !important;
    }
    </style>
    """,
    unsafe_allow_html=True
)

conn = sqlite3.connect("churn_predictions.db", check_same_thread=False)
cursor = conn.cursor()

cursor.execute("""
CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TEXT,
    input_data TEXT,
    prediction TEXT
)
""")

conn.commit()

print(os.getcwd())

data = pd.read_csv("cleaned_customer_churn.csv")

model = pickle.load(open("final_churn_model.pkl", "rb"))

st.title("Customer Churn Prediction Dashboard")

st.subheader("Dataset Preview")
st.write(data.head())

st.subheader("Churn Distribution")

fig, ax = plt.subplots()
sns.countplot(x='Customer Status', data=data, ax=ax)

st.pyplot(fig)

st.subheader("Monthly Charges")

fig, ax = plt.subplots()
sns.histplot(data['Monthly Charge'], ax=ax)

st.pyplot(fig)

st.subheader("Tenure Distribution")

fig, ax = plt.subplots()
sns.histplot(data['Tenure in Months'], ax=ax)

st.pyplot(fig)

st.subheader("Correlation Heatmap")

fig, ax = plt.subplots(figsize=(10,8))
sns.heatmap(data.corr(), ax=ax)

st.pyplot(fig)

st.subheader("Feature Importance")

feature_importance = model.feature_importances_

features = data.drop('Customer Status', axis=1).columns

importance_df = pd.DataFrame({
    'Feature': features,
    'Importance': feature_importance
})

importance_df = importance_df.sort_values(by='Importance', ascending=False)

st.write(importance_df.head(10))

st.subheader("Predict Customer Churn")

input_data = []

for column in data.drop('Customer Status', axis=1).columns:
    value = st.number_input(f"Enter {column}", 0.0)
    input_data.append(value)

if st.button("Predict"):
    prediction = model.predict([input_data])

    result = "Churn" if prediction[0] == 1 else "No Churn"

    if prediction[0] == 1:
        st.error("Customer Will Churn")
    else:
        st.success("Customer Will Stay")

    # Save to DB
    cursor.execute("""
        INSERT INTO predictions (timestamp, input_data, prediction)
        VALUES (?, ?, ?)
    """, (
        datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        str(input_data),
        result
    ))

    conn.commit()

    st.markdown("---")
st.markdown("### 📊 Prediction History")

df_history = pd.read_sql_query("SELECT * FROM predictions", conn)
st.dataframe(df_history)

st.subheader("Manage History")

df_history = pd.read_sql_query("SELECT * FROM predictions", conn)

ids_to_delete = st.multiselect(
    "Select records to delete",
    df_history["id"]
)

if st.button("Delete Selected Records"):
    if len(ids_to_delete) > 0:
        cursor.executemany(
            "DELETE FROM predictions WHERE id = ?",
            [(i,) for i in ids_to_delete]
        )
        conn.commit()
        st.success(f"Deleted {len(ids_to_delete)} records")
    else:
        st.warning("No records selected")

df_history = pd.read_sql_query("SELECT * FROM predictions", conn)
st.dataframe(df_history)