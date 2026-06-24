"""
Heart Disease Prediction — Web App (Flask)
Run AFTER running heart_disease_pipeline.py at least once
(it needs heart_disease_model.pkl, scaler.pkl, feature_names.pkl)

Run : python app.py
Open: http://127.0.0.1:5000
"""

from flask import Flask, request, jsonify, render_template_string
import joblib
import numpy as np
import os

app = Flask(__name__)

MODEL_PATH    = "heart_disease_model.pkl"
SCALER_PATH   = "scaler.pkl"
FEATURES_PATH = "feature_names.pkl"

model         = None
scaler        = None
feature_names = None
MODEL_LOADED  = False

if all(os.path.exists(p) for p in [MODEL_PATH, SCALER_PATH, FEATURES_PATH]):
    model         = joblib.load(MODEL_PATH)
    scaler        = joblib.load(SCALER_PATH)
    feature_names = joblib.load(FEATURES_PATH)
    MODEL_LOADED  = True
    print(f"✅ Model loaded with features: {feature_names}")
else:
    print("⚠️  Model files not found! Run heart_disease_pipeline.py first.")

# Field metadata for the UI (label, help text, input type, options)
FIELD_META = {
    "age"      : {"label": "Age",                     "type": "number", "min": 1,  "max": 120, "default": 50},
    "sex"      : {"label": "Sex",                      "type": "select", "options": [("0","Female"),("1","Male")]},
    "cp"       : {"label": "Chest Pain Type",          "type": "select", "options": [("0","Typical Angina"),("1","Atypical Angina"),("2","Non-anginal Pain"),("3","Asymptomatic")]},
    "trestbps" : {"label": "Resting Blood Pressure (mmHg)", "type": "number", "min": 80, "max": 220, "default": 120},
    "chol"     : {"label": "Cholesterol (mg/dl)",      "type": "number", "min": 100,"max": 600, "default": 200},
    "fbs"      : {"label": "Fasting Blood Sugar > 120 mg/dl", "type": "select", "options": [("0","No"),("1","Yes")]},
    "restecg"  : {"label": "Resting ECG Result",       "type": "select", "options": [("0","Normal"),("1","ST-T Abnormality"),("2","LV Hypertrophy")]},
    "thalach"  : {"label": "Max Heart Rate Achieved",  "type": "number", "min": 60, "max": 220, "default": 150},
    "exang"    : {"label": "Exercise Induced Angina",  "type": "select", "options": [("0","No"),("1","Yes")]},
    "oldpeak"  : {"label": "ST Depression (oldpeak)",  "type": "number", "min": 0,  "max": 10,  "step": "0.1", "default": 1.0},
    "slope"    : {"label": "Slope of ST Segment",      "type": "select", "options": [("0","Upsloping"),("1","Flat"),("2","Downsloping")]},
    "ca"       : {"label": "Major Vessels Colored (0-4)", "type": "select", "options": [("0","0"),("1","1"),("2","2"),("3","3"),("4","4")]},
    "thal"     : {"label": "Thalassemia",               "type": "select", "options": [("0","Normal"),("1","Fixed Defect"),("2","Reversible Defect"),("3","Unknown")]},
}


def build_form_html():
    """Dynamically build form fields for whatever features the model uses."""
    if not feature_names:
        return "<p style='color:#f85149'>⚠️ Model not loaded. Run the pipeline script first.</p>"

    html = ""
    for feat in feature_names:
        meta = FIELD_META.get(feat, {"label": feat.title(), "type": "number", "default": 0})
        if meta["type"] == "select":
            options_html = "".join(
                f'<option value="{val}">{label}</option>' for val, label in meta["options"]
            )
            html += f"""
            <div class="form-group">
              <label>{meta['label']}</label>
              <select name="{feat}" id="f_{feat}">{options_html}</select>
            </div>"""
        else:
            extra = f'step="{meta.get("step","1")}"'
            html += f"""
            <div class="form-group">
              <label>{meta['label']}</label>
              <input type="number" name="{feat}" id="f_{feat}"
                     min="{meta.get('min','')}" max="{meta.get('max','')}" {extra}
                     value="{meta.get('default', 0)}"/>
            </div>"""
    return html


HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1.0"/>
<title>Heart Disease Risk Predictor</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    font-family: 'Segoe UI', sans-serif; background: #0d1117;
    color: #e6edf3; padding: 30px 20px; min-height: 100vh;
  }
  .container { max-width: 760px; margin: 0 auto; }
  h1 {
    text-align: center; font-size: 1.9rem; margin-bottom: 6px;
    background: linear-gradient(90deg, #f78166, #ff6b8a);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
  }
  .subtitle { text-align: center; color: #8b949e; font-size: 0.9rem; margin-bottom: 28px; }

  .card { background: #161b22; border: 1px solid #30363d; border-radius: 14px; padding: 26px; margin-bottom: 22px; }
  .card h2 { font-size: 1rem; color: #f78166; margin-bottom: 18px; }

  .form-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }
  .form-group label { font-size: 0.82rem; color: #8b949e; display: block; margin-bottom: 6px; }
  .form-group input, .form-group select {
    width: 100%; background: #21262d; border: 1px solid #30363d; border-radius: 8px;
    color: #e6edf3; padding: 9px 12px; font-size: 0.88rem; outline: none;
  }
  .form-group input:focus, .form-group select:focus { border-color: #f78166; }

  .predict-btn {
    width: 100%; padding: 14px; border-radius: 10px; border: none; margin-top: 22px;
    background: linear-gradient(90deg, #f78166, #ff6b8a); color: white;
    font-size: 1rem; font-weight: 600; cursor: pointer; transition: opacity 0.2s;
  }
  .predict-btn:hover { opacity: 0.85; }
  .predict-btn:disabled { opacity: 0.4; cursor: not-allowed; }

  #result-card { display: none; }
  .risk-display { text-align: center; padding: 20px 0; }
  .risk-badge {
    display: inline-block; padding: 16px 36px; border-radius: 14px;
    font-size: 1.4rem; font-weight: 700; margin-bottom: 14px;
  }
  .risk-high { background: #2d1515; border: 2px solid #f85149; color: #f85149; }
  .risk-low  { background: #15291d; border: 2px solid #3fb950; color: #3fb950; }

  .prob-bar-wrap { background: #21262d; border-radius: 50px; height: 14px; margin: 16px 0 6px; }
  .prob-bar { height: 14px; border-radius: 50px; transition: width 1s ease; }
  .prob-label { text-align: center; font-size: 0.85rem; color: #8b949e; }

  .disclaimer {
    background: #1c1f0d; border: 1px solid #5a5a1f; border-radius: 10px;
    padding: 14px 18px; font-size: 0.8rem; color: #d2c75a; margin-top: 16px;
  }
  .error-box { background: #2d1515; border: 1px solid #f85149; border-radius: 10px; padding: 14px; color: #f85149; }
  .warning-box { background: #2d2410; border: 1px solid #d29922; border-radius: 10px; padding: 14px; color: #d29922; text-align:center; }
</style>
</head>
<body>
<div class="container">
  <h1>❤️ Heart Disease Risk Predictor</h1>
  <p class="subtitle">ML-powered pre-screening tool — for educational use only</p>

  {% if not model_loaded %}
  <div class="warning-box">
    ⚠️ Model not found. Please run <code>python heart_disease_pipeline.py</code> first to train and save the model.
  </div>
  {% endif %}

  <div class="card">
    <h2>📋 Patient Information</h2>
    <form id="predict-form">
      <div class="form-grid">
        {{ form_fields | safe }}
      </div>
      <button type="button" class="predict-btn" onclick="predict()" {{ 'disabled' if not model_loaded else '' }}>
        🔍 Predict Risk
      </button>
    </form>
  </div>

  <div class="card" id="result-card">
    <h2>📊 Prediction Result</h2>
    <div id="result-content"></div>
  </div>
</div>

<script>
async function predict() {
  const form = document.getElementById('predict-form');
  const data = {};
  new FormData(form).forEach((v,k) => data[k] = parseFloat(v));

  const card = document.getElementById('result-card');
  const content = document.getElementById('result-content');
  card.style.display = 'block';
  content.innerHTML = '<p style="color:#8b949e;text-align:center">⏳ Analyzing...</p>';

  try {
    const res = await fetch('/predict', {
      method: 'POST',
      headers: {'Content-Type':'application/json'},
      body: JSON.stringify(data)
    });
    const result = await res.json();

    if (result.error) {
      content.innerHTML = `<div class="error-box">❌ ${result.error}</div>`;
      return;
    }

    const isHigh = result.prediction === 1;
    const prob   = (result.probability * 100).toFixed(1);
    const barColor = isHigh ? '#f85149' : '#3fb950';

    content.innerHTML = `
      <div class="risk-display">
        <div class="risk-badge ${isHigh ? 'risk-high' : 'risk-low'}">
          ${isHigh ? '⚠️ High Risk of Heart Disease' : '✅ Low Risk of Heart Disease'}
        </div>
        <div class="prob-bar-wrap">
          <div class="prob-bar" style="width:${prob}%; background:${barColor}"></div>
        </div>
        <div class="prob-label">Predicted probability of heart disease: <strong>${prob}%</strong></div>
      </div>
      <div class="disclaimer">
        ⚠️ <strong>Disclaimer:</strong> This is an educational ML demo, NOT a medical diagnosis.
        Always consult a qualified healthcare professional for actual diagnosis and treatment.
      </div>
    `;
  } catch(e) {
    content.innerHTML = '<div class="error-box">⚠️ Connection error. Make sure the Flask server is running.</div>';
  }
}
</script>
</body>
</html>
"""


@app.route("/")
def index():
    return render_template_string(HTML, form_fields=build_form_html(), model_loaded=MODEL_LOADED)


@app.route("/predict", methods=["POST"])
def predict():
    if not MODEL_LOADED:
        return jsonify({"error": "Model not loaded. Run heart_disease_pipeline.py first."}), 400

    try:
        data = request.get_json()
        # Build feature vector in correct order
        features = [data.get(f, 0) for f in feature_names]
        X = np.array(features).reshape(1, -1)

        # Random Forest doesn't need scaling, but we keep this consistent
        prediction = model.predict(X)[0]
        probability = model.predict_proba(X)[0][1]

        return jsonify({
            "prediction" : int(prediction),
            "probability": float(probability),
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    print("🚀 Starting Heart Disease Prediction Web App...")
    print("   Open http://127.0.0.1:5000 in your browser\n")
    if not MODEL_LOADED:
        print("⚠️  WARNING: Model files not found!")
        print("   Run 'python heart_disease_pipeline.py' first to train and save the model.\n")
    app.run(debug=True, port=5000)
