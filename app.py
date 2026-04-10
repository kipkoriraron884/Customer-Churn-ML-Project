from flask import Flask, render_template, request, redirect, session
from flask import Flask, render_template, request
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

app = Flask(__name__)
app.secret_key = "group4secret"
# Load ONLY model
model = pickle.load(open("churn_model.pkl", "rb"))

# Load dataset
data = pd.read_csv("customer_churn.csv")

def generate_charts():
    if not os.path.exists("static"):
        os.makedirs("static")

    print("Columns in dataset:")
    print(data.columns)

    # 1. Customer Status Distribution
    plt.figure()
    data['Customer Status'].value_counts().plot(kind='bar')
    plt.title("Customer Status Distribution")
    plt.xlabel("Customer Status")
    plt.ylabel("Customers")
    plt.savefig("static/churn_chart.png")
    plt.close()

    # 2. Monthly Charge vs Customer Status
    plt.figure()
    sns.boxplot(x='Customer Status', y='Monthly Charge', data=data)
    plt.title("Monthly Charges vs Customer Status")
    plt.savefig("static/charges_chart.png")
    plt.close()

    # 3. Tenure vs Customer Status
    plt.figure()
    sns.boxplot(x='Customer Status', y='Tenure in Months', data=data)
    plt.title("Tenure vs Customer Status")
    plt.savefig("static/tenure_chart.png")
    plt.close()

# Generate charts once
generate_charts()

@app.route("/", methods=["GET", "POST"])
def login():

    error = ""

    if request.method == "POST":

        password = request.form["password"]

        if password == "Group5":
            session["logged_in"] = True
            return redirect("/home")
        else:
            error = "Wrong Password"

    return render_template("login.html", error=error)

@app.route("/home")
def home():

    if not session.get("logged_in"):
        return redirect("/")

    return render_template("home.html")

@app.route("/dashboard", methods=["GET", "POST"])
def index():

    if not session.get("logged_in"):
        return redirect("/")

    result = ""
    probability = ""
    risk = ""

    if request.method == "POST":
        try:
            tenure = float(request.form["tenure"])
            monthly = float(request.form["monthly"])
            contract = float(request.form["contract"])

            # Direct input (NO SCALING)
            customer = np.array([[tenure, monthly, contract]])

            prediction = model.predict(customer)[0]

            # Only calculate probability if model supports it
            if hasattr(model, "predict_proba"):
                prob = model.predict_proba(customer)[0][1]
                probability = round(prob * 100, 2)
            else:
                probability = "N/A"

            if prediction == 1:
                result = "Customer is likely to CHURN"
            else:
                result = "Customer will STAY"

            if isinstance(probability, float):
                if probability > 70:
                    risk = "HIGH RISK"
                elif probability > 40:
                    risk = "MEDIUM RISK"
                else:
                    risk = "LOW RISK"
            else:
                risk = "Risk Not Available"

        except Exception as e:
            result = f"Error: {str(e)}"

    return render_template(
        "index.html",
        result=result,
        probability=probability,
        risk=risk
    )

@app.route("/logout")
def logout():
    session.clear()
    return redirect("/")

if __name__ == "__main__":
    app.run(debug=True)