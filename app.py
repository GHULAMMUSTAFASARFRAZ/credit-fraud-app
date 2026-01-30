from flask import Flask, render_template, request
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC

app = Flask(__name__)

# -------------------------------
# LOAD DATA
# -------------------------------
data = pd.read_csv("credit_card.csv")

X = data.drop("Class", axis=1)
y = data["Class"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# -------------------------------
# TRAIN MODELS
# -------------------------------
lr = LinearRegression().fit(X_train, y_train)
nb = GaussianNB().fit(X_train, y_train)
svm = SVC().fit(X_train, y_train)

# -------------------------------
# ROUTES
# -------------------------------
@app.route("/", methods=["GET", "POST"])
def index():
    result = None

    if request.method == "POST":
        time = float(request.form["time"])
        amount = float(request.form["amount"])

        # ✅ PROFESSIONAL FEATURE HANDLING
        input_data = pd.DataFrame(0, index=[0], columns=X.columns)

        if "Time" in input_data.columns:
            input_data["Time"] = time

        if "Amount" in input_data.columns:
            input_data["Amount"] = amount

        # Predictions
        lr_pred = 1 if lr.predict(input_data)[0] > 0.5 else 0
        nb_pred = nb.predict(input_data)[0]
        svm_pred = svm.predict(input_data)[0]

        result = {
            "lr": "Fraud" if lr_pred == 1 else "Normal",
            "nb": "Fraud" if nb_pred == 1 else "Normal",
            "svm": "Fraud" if svm_pred == 1 else "Normal"
        }

    return render_template("index.html", result=result)


if __name__ == "__main__":
    app.run(debug=True)
