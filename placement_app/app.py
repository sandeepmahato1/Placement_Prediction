from flask import Flask, render_template, request
import numpy as np
import pickle
import os

app = Flask(__name__)

# Paths to model files
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model", "placement_model.pkl")
SCALER_PATH = os.path.join(BASE_DIR, "model", "scaler.pkl")

# Load model and scaler
model = pickle.load(open(MODEL_PATH, "rb"))
scaler = pickle.load(open(SCALER_PATH, "rb"))

def to_binary(val):
    """
    Convert common user inputs to 0/1.
    Accepts: 'yes','no','y','n','1','0','true','false' or numeric 1/0.
    Falls back to 0 if unrecognized.
    """
    if val is None:
        return 0
    # if already numeric
    try:
        iv = int(float(val))
        if iv in (0,1):
            return iv
    except:
        pass
    s = str(val).strip().lower()
    if s in ("yes","y","1","true","t","present","active"):
        return 1
    if s in ("no","n","0","false","f","absent","inactive"):
        return 0
    # fallback
    return 0

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        # Collect inputs from form (names match index.html below)
        cgpa = float(request.form.get("cgpa", 0))
        internships = float(request.form.get("internships", 0))
        projects = float(request.form.get("projects", 0))
        workshops = float(request.form.get("workshops", 0))  # can be count or rating
        aptitude = float(request.form.get("aptitude", 0))
        softskills = float(request.form.get("softskills", 0))
        extracurricular = request.form.get("extracurricular", "No")
        training = request.form.get("training", "No")
        ssc = float(request.form.get("ssc", 0))
        hsc = float(request.form.get("hsc", 0))

        # Convert binary-like fields to 0/1
        extracurricular_val = to_binary(extracurricular)
        training_val = to_binary(training)

        # Build input in the SAME order used for training
        # (StudentID was dropped during training)
        input_data = np.array([[cgpa,
                                internships,
                                projects,
                                workshops,
                                aptitude,
                                softskills,
                                extracurricular_val,
                                training_val,
                                ssc,
                                hsc]], dtype=float)

        # Scale using saved scaler and predict
        input_scaled = scaler.transform(input_data)
        pred = model.predict(input_scaled)[0]
        prob = model.predict_proba(input_scaled)[0][1]

        return render_template("result.html",
                               result=int(pred),
                               probability=round(float(prob), 4))
    except Exception as e:
        return f"Error during prediction: {e}", 500

if __name__ == "__main__":
    app.run(debug=True)
