import pickle

import numpy as np
from flask import Flask, jsonify, render_template, request

app = Flask(__name__)

# Load trained model
with open("model.pkl", "rb") as file:
    model = pickle.load(file)

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        study = float(request.form.get("weekly_study_hours", ""))
        attendance = float(request.form.get("attendance", ""))
        participation = float(request.form.get("class_participation", ""))
    except ValueError:
        return jsonify(
            {
                "error": "Please enter valid numeric values for all inputs.",
            }
        )

    if study < 0 or attendance < 0 or participation < 0:
        return jsonify(
            {
                "error": "Inputs must be zero or greater.",
            }
        )

    data = np.array([[study, attendance, participation]])

    prediction = model.predict(data)[0]
    proba = model.predict_proba(data)[0]
    confidence = round(float(np.max(proba)) * 100, 2)

    return jsonify(
        {
            "prediction_text": f"Predicted Grade: {prediction}",
            "confidence_text": f"Confidence: {confidence}%",
        }
    )

if __name__ == "__main__":
    app.run(debug=True)
