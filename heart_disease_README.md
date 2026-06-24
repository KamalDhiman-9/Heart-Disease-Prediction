# ❤️ Heart Disease Prediction Using Machine Learning
### Classification Models Comparison | Major Project

---

## 📌 Project Overview

This project develops a **supervised machine learning system** to predict whether
a patient has heart disease, based on clinical and demographic parameters. Four
classification models are trained, hyperparameter-tuned, and compared, with the
best-performing model deployed via an interactive **Flask web app**.

### Objectives
- Predict heart disease presence (target: 0 or 1) from patient data
- Compare **Logistic Regression, Decision Tree, Random Forest,** and a **Neural Network**
- Tune hyperparameters using **GridSearchCV** and **RandomizedSearchCV**
- Evaluate using **Accuracy, Precision, Recall, F1-Score, ROC-AUC**
- Interpret feature importance to identify key risk factors
- Deploy the best model via a web interface

### Target Audience
- Hospitals & clinics — pre-screening patients
- Health insurance providers — risk assessment
- Data scientists & healthcare researchers — preventive analytics

---

## 📁 Project Structure

```
heart-disease-prediction/
│
├── heart_disease_pipeline.py   ← Main ML pipeline (train, tune, evaluate)
├── app.py                      ← Flask web app for predictions
├── heart.csv                   ← Dataset (download from Google Drive link)
│
├── heart_disease_model.pkl     ← Generated: trained Random Forest model
├── scaler.pkl                  ← Generated: fitted StandardScaler
├── feature_names.pkl           ← Generated: feature column order
├── heart_disease_nn.keras      ← Generated: trained Neural Network (if TF installed)
│
├── chart_01_target_distribution.png
├── chart_02_age_sex_analysis.png
├── chart_03_correlation_heatmap.png
├── chart_04_clinical_features.png
├── chart_05_model_comparison.png
├── chart_06_roc_curves.png
├── chart_07_confusion_matrices.png
├── chart_08_feature_importance.png
│
└── README.md                   ← This file
```

---

## 📥 Dataset

**Download from:**
> https://drive.google.com/file/d/1k3Yhgzrgzl9CbdGXuZvK7WgbZ8kVx56I/view?usp=sharing

Save the file as **`heart.csv`** in the same folder as `heart_disease_pipeline.py`.

### Expected Features

| Feature | Description |
|---------|-------------|
| `age` | Patient age in years |
| `sex` | 0 = Female, 1 = Male |
| `cp` | Chest pain type (0–3) |
| `trestbps` | Resting blood pressure (mmHg) |
| `chol` | Serum cholesterol (mg/dl) |
| `fbs` | Fasting blood sugar > 120 mg/dl (0/1) |
| `restecg` | Resting ECG result (0–2) |
| `thalach` | Maximum heart rate achieved |
| `exang` | Exercise-induced angina (0/1) |
| `oldpeak` | ST depression induced by exercise |
| `slope` | Slope of peak exercise ST segment |
| `ca` | Number of major vessels colored (0–4) |
| `thal` | Thalassemia type (0–3) |
| `target` | 0 = No disease, 1 = Disease present |

> **Note:** If `heart.csv` is not found, the script auto-generates a synthetic
> demo dataset so you can run and test the full pipeline immediately.

---

## ⚙️ Requirements & Installation

```bash
pip install pandas numpy matplotlib seaborn scikit-learn tensorflow joblib flask
```

| Library | Purpose |
|---------|---------|
| `pandas`, `numpy` | Data handling |
| `matplotlib`, `seaborn` | Visualizations |
| `scikit-learn` | ML models, tuning, evaluation metrics |
| `tensorflow` | Feedforward Neural Network |
| `joblib` | Save/load trained models |
| `flask` | Web deployment |

> If TensorFlow is not installed, the pipeline automatically skips the Neural
> Network and continues with the other 3 models.

---

## ▶️ How to Run

### Step 1 — Run the full ML pipeline
```bash
python heart_disease_pipeline.py
```
This trains all 4 models, tunes hyperparameters, generates 8 charts, and
saves the best model for deployment.

### Step 2 — Launch the prediction web app
```bash
python app.py
```
Open **http://127.0.0.1:5000** and enter patient details to get a real-time
risk prediction.

---

## 🔬 ML Pipeline (10 Steps)

```
 1. Load Dataset (CSV / synthetic fallback)
 2. Data Understanding & Cleaning
    • Missing value handling
    • Categorical encoding awareness
 3. Exploratory Data Analysis
    • Target distribution, age/sex analysis
    • Correlation heatmap, clinical feature boxplots
 4. Data Preprocessing
    • Train/test split (80/20, stratified)
    • StandardScaler feature scaling
 5. Model Building + Hyperparameter Tuning
    • Logistic Regression  → GridSearchCV
    • Decision Tree        → GridSearchCV
    • Random Forest        → RandomizedSearchCV
    • Neural Network       → Feedforward (Keras)
 6. Model Evaluation
    • Accuracy, Precision, Recall, F1, ROC-AUC
 7. Visualization
    • Model comparison bar chart
    • ROC curves (all models)
    • Confusion matrices
 8. Feature Importance Analysis (Random Forest)
 9. Save Best Model (.pkl) for deployment
10. Final Summary Report
```

---

## 🤖 Models & Tuning Details

| Model | Tuning Method | Hyperparameters Tuned |
|-------|---------------|----------------------|
| **Logistic Regression** | GridSearchCV | `C`, `penalty`, `solver` |
| **Decision Tree** | GridSearchCV | `max_depth`, `min_samples_split`, `criterion` |
| **Random Forest** | RandomizedSearchCV | `n_estimators`, `max_depth`, `min_samples_split`, `max_features` |
| **Neural Network** | Manual architecture | 2 hidden layers (32→16), Dropout, Adam optimizer |

All tuning uses **5-fold cross-validation** optimized for **ROC-AUC**.

---

## 📊 Evaluation Metrics Explained

| Metric | What It Measures |
|--------|------------------|
| **Accuracy** | Overall % of correct predictions |
| **Precision** | Of predicted "disease" cases, how many were correct |
| **Recall** | Of actual "disease" cases, how many were caught |
| **F1-Score** | Harmonic mean of Precision & Recall |
| **ROC-AUC** | Model's ability to distinguish disease vs no-disease across thresholds |

> In healthcare, **Recall** is often prioritized — missing a sick patient
> (false negative) is usually worse than a false alarm.

---

## 📈 Charts Generated (8 Total)

| Chart | What It Shows |
|-------|---------------|
| `chart_01_target_distribution` | Disease vs no-disease case counts |
| `chart_02_age_sex_analysis` | Age histograms + gender breakdown by diagnosis |
| `chart_03_correlation_heatmap` | Feature correlation matrix |
| `chart_04_clinical_features` | Boxplots of chol, BP, heart rate, oldpeak by diagnosis |
| `chart_05_model_comparison` | Side-by-side metrics for all 4 models |
| `chart_06_roc_curves` | ROC curve comparison across models |
| `chart_07_confusion_matrices` | Confusion matrix for each model |
| `chart_08_feature_importance` | Random Forest feature importance ranking |

---

## 🌐 Web App Features

- Dynamic form generated from actual dataset features
- Dropdown selectors for categorical fields (sex, chest pain type, etc.)
- Real-time risk prediction with probability score
- Visual risk indicator (color-coded High/Low risk badge)
- Medical disclaimer for responsible use

---

## 🐛 Common Issues & Fixes

| Problem | Cause | Fix |
|---------|-------|-----|
| `FileNotFoundError: heart.csv` | Dataset not downloaded | Download from Drive link, rename to `heart.csv` |
| `Model not loaded` in web app | Pipeline not run yet | Run `python heart_disease_pipeline.py` first |
| TensorFlow import error | Not installed | `pip install tensorflow` (NN will be skipped otherwise) |
| Low recall score | Imbalanced classes | Consider `class_weight='balanced'` in models |
| GridSearchCV slow | Too many combinations | Reduce `cv` folds or parameter grid size |

---

## 🚀 Ideas to Extend This Project

1. **SHAP/LIME Interpretability** — Explain individual predictions
2. **Ensemble Voting Classifier** — Combine all 4 models for final prediction
3. **Patient Risk Report PDF** — Auto-generate downloadable risk reports
4. **Streamlit Dashboard** — Alternative deployment with built-in charts
5. **Database Integration** — Store patient predictions in SQLite
6. **API Authentication** — Secure the prediction endpoint for production use

---

## 📚 Technologies Used

**Python · Pandas · NumPy · Matplotlib · Seaborn · Scikit-learn · TensorFlow/Keras · Flask · Joblib**

**Models:** Logistic Regression · Decision Tree · Random Forest · Feedforward Neural Network
**Tuning:** GridSearchCV · RandomizedSearchCV
**Metrics:** Accuracy · Precision · Recall · F1-Score · ROC-AUC

---

⚠️ **Disclaimer:** This project is for educational purposes only and should never
be used as a substitute for professional medical diagnosis.

---

*Built as an AI/ML Major Project — Heart Disease Prediction Using Machine Learning*
