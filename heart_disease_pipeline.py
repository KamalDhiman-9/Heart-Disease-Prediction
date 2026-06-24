# ============================================================
#   Heart Disease Prediction Using Machine Learning
#   Classification Models — Full ML Pipeline
# ============================================================
#
#   Models    : Logistic Regression, Decision Tree,
#               Random Forest, Feedforward Neural Network
#   Tuning    : GridSearchCV / RandomizedSearchCV
#   Metrics   : Accuracy, Precision, Recall, F1, ROC-AUC
#
# ============================================================

# ── STEP 1: Install & Import Libraries ───────────────────────
# pip install pandas numpy matplotlib seaborn scikit-learn tensorflow joblib

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
import joblib
warnings.filterwarnings('ignore')

from sklearn.model_selection import (
    train_test_split, GridSearchCV, RandomizedSearchCV, cross_val_score
)
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix, classification_report
)

# Plot styling
sns.set_theme(style="darkgrid")
plt.rcParams.update({
    "figure.facecolor": "#0d1117", "axes.facecolor": "#161b22",
    "axes.edgecolor": "#30363d", "axes.labelcolor": "#e6edf3",
    "xtick.color": "#8b949e", "ytick.color": "#8b949e",
    "text.color": "#e6edf3", "grid.color": "#21262d",
})
COLORS = ["#58a6ff", "#3fb950", "#f78166", "#d2a8ff", "#ffa657"]

print("=" * 65)
print("  Heart Disease Prediction Using Machine Learning")
print("  Classification Models Comparison")
print("=" * 65)


# ── STEP 2: Load Dataset ──────────────────────────────────────
# Download dataset from:
# https://drive.google.com/file/d/1k3Yhgzrgzl9CbdGXuZvK7WgbZ8kVx56I/view?usp=sharing
# Save as 'heart.csv' in the same folder as this script.

print("\n📂 Loading dataset...")
try:
    df = pd.read_csv("heart.csv")
    print(f"✅ Dataset loaded: {df.shape[0]} rows × {df.shape[1]} columns")
except FileNotFoundError:
    print("⚠️  Dataset file not found. Generating synthetic demo data...")
    print("   Please download the real dataset from the Google Drive link in the project PDF.")
    np.random.seed(42)
    n = 500

    df = pd.DataFrame({
        "age"      : np.random.randint(29, 78, n),
        "sex"      : np.random.randint(0, 2, n),
        "cp"       : np.random.randint(0, 4, n),
        "trestbps" : np.random.randint(94, 200, n),
        "chol"     : np.random.randint(126, 565, n),
        "fbs"      : np.random.randint(0, 2, n),
        "restecg"  : np.random.randint(0, 3, n),
        "thalach"  : np.random.randint(71, 202, n),
        "exang"    : np.random.randint(0, 2, n),
        "oldpeak"  : np.round(np.random.uniform(0, 6.2, n), 1),
        "slope"    : np.random.randint(0, 3, n),
        "ca"       : np.random.randint(0, 5, n),
        "thal"     : np.random.randint(0, 4, n),
    })
    # Create a target with some realistic correlation to features
    risk_score = (
        (df["age"] > 50).astype(int) * 0.3 +
        (df["cp"] >= 2).astype(int) * 0.3 +
        (df["chol"] > 240).astype(int) * 0.2 +
        (df["thalach"] < 140).astype(int) * 0.3 +
        (df["exang"] == 1).astype(int) * 0.3 +
        np.random.uniform(0, 0.5, n)
    )
    df["target"] = (risk_score > risk_score.median()).astype(int)
    print(f"✅ Synthetic dataset generated: {df.shape[0]} rows × {df.shape[1]} columns")


# ── STEP 3: Data Understanding & Cleaning ─────────────────────
print("\n" + "=" * 65)
print("  STEP 3: DATA UNDERSTANDING & CLEANING")
print("=" * 65)

print("\n📋 First 5 rows:")
print(df.head().to_string(index=False))

print("\n📊 Dataset Info:")
print(f"   Shape   : {df.shape}")
print(f"   Columns : {list(df.columns)}")

print("\n🔍 Missing Values:")
missing = df.isnull().sum()
missing = missing[missing > 0]
print(missing if not missing.empty else "   ✅ No missing values found.")

# Handle missing values if any (median for numeric, mode for categorical)
for col in df.columns:
    if df[col].isnull().sum() > 0:
        if df[col].dtype in ['float64', 'int64']:
            df[col].fillna(df[col].median(), inplace=True)
        else:
            df[col].fillna(df[col].mode()[0], inplace=True)

print("\n📈 Target Distribution:")
target_col = "target" if "target" in df.columns else df.columns[-1]
print(df[target_col].value_counts())
print(f"   Class balance: {df[target_col].value_counts(normalize=True).round(3).to_dict()}")

print("\n📊 Descriptive Statistics:")
print(df.describe().to_string())

# Identify categorical columns commonly found in heart disease datasets
categorical_cols = [c for c in ["cp", "thal", "slope", "restecg", "sex", "fbs", "exang", "ca"]
                   if c in df.columns]
print(f"\n🏷️  Categorical columns detected: {categorical_cols}")


# ── STEP 4: Exploratory Data Analysis ────────────────────────
print("\n" + "=" * 65)
print("  STEP 4: EXPLORATORY DATA ANALYSIS (EDA)")
print("=" * 65)

# ── 4A: Target Distribution ──────────────────────────────────
print("\n📊 Generating: Target Distribution chart...")
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
fig.patch.set_facecolor("#0d1117")
fig.suptitle("Heart Disease Target Distribution", fontsize=14, fontweight="bold", color="#e6edf3")

target_counts = df[target_col].value_counts()
axes[0].set_facecolor("#161b22")
bars = axes[0].bar(["No Disease (0)", "Disease (1)"], target_counts.sort_index().values,
                   color=["#3fb950", "#f78166"], edgecolor="#0d1117")
for bar, val in zip(bars, target_counts.sort_index().values):
    axes[0].text(bar.get_x()+bar.get_width()/2, bar.get_height()+2, str(val),
                ha="center", fontweight="bold", color="#e6edf3")
axes[0].set_title("Case Counts", color="#e6edf3")
axes[0].set_ylabel("Patients", color="#8b949e")

axes[1].set_facecolor("#161b22")
axes[1].pie(target_counts.values, labels=["No Disease","Disease"],
           autopct="%1.1f%%", colors=["#3fb950","#f78166"], startangle=90,
           textprops={"color":"#e6edf3"})
axes[1].set_title("Class Balance", color="#e6edf3")
plt.tight_layout()
plt.savefig("chart_01_target_distribution.png", dpi=120, bbox_inches="tight", facecolor="#0d1117")
plt.show()
print("✅ Saved: chart_01_target_distribution.png")


# ── 4B: Age & Sex Analysis ────────────────────────────────────
print("\n📊 Generating: Age & Sex Analysis chart...")
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
fig.patch.set_facecolor("#0d1117")
fig.suptitle("Age & Gender Distribution", fontsize=14, fontweight="bold", color="#e6edf3")

axes[0].set_facecolor("#161b22")
for t, c, label in [(0, "#3fb950", "No Disease"), (1, "#f78166", "Disease")]:
    subset = df[df[target_col] == t]["age"]
    axes[0].hist(subset, bins=15, alpha=0.6, label=label, color=c)
axes[0].set_title("Age Distribution by Diagnosis", color="#e6edf3")
axes[0].set_xlabel("Age", color="#8b949e")
axes[0].set_ylabel("Count", color="#8b949e")
axes[0].legend(facecolor="#21262d", labelcolor="#e6edf3")

if "sex" in df.columns:
    axes[1].set_facecolor("#161b22")
    sex_target = pd.crosstab(df["sex"], df[target_col])
    sex_target.plot(kind="bar", ax=axes[1], color=["#3fb950","#f78166"])
    axes[1].set_title("Disease by Gender (0=Female, 1=Male)", color="#e6edf3")
    axes[1].set_xlabel("Sex", color="#8b949e")
    axes[1].set_ylabel("Count", color="#8b949e")
    axes[1].legend(["No Disease","Disease"], facecolor="#21262d", labelcolor="#e6edf3")
    axes[1].tick_params(axis='x', rotation=0)

plt.tight_layout()
plt.savefig("chart_02_age_sex_analysis.png", dpi=120, bbox_inches="tight", facecolor="#0d1117")
plt.show()
print("✅ Saved: chart_02_age_sex_analysis.png")


# ── 4C: Correlation Heatmap ───────────────────────────────────
print("\n📊 Generating: Correlation Heatmap...")
fig, ax = plt.subplots(figsize=(11, 9))
fig.patch.set_facecolor("#0d1117")
ax.set_facecolor("#161b22")
corr = df.corr()
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", ax=ax,
           linewidths=0.5, linecolor="#30363d", annot_kws={"size":8,"color":"#e6edf3"})
ax.set_title("Feature Correlation Heatmap", color="#e6edf3", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig("chart_03_correlation_heatmap.png", dpi=120, bbox_inches="tight", facecolor="#0d1117")
plt.show()
print("✅ Saved: chart_03_correlation_heatmap.png")

print(f"\n📊 Top correlations with target:")
print(corr[target_col].sort_values(ascending=False).drop(target_col).head(8))


# ── 4D: Key Clinical Feature Distributions ───────────────────
print("\n📊 Generating: Clinical Features chart...")
clinical_features = [c for c in ["chol","trestbps","thalach","oldpeak"] if c in df.columns]

if clinical_features:
    fig, axes = plt.subplots(1, len(clinical_features), figsize=(4*len(clinical_features), 4.5))
    fig.patch.set_facecolor("#0d1117")
    fig.suptitle("Clinical Feature Distributions by Diagnosis", fontsize=13,
                fontweight="bold", color="#e6edf3")
    if len(clinical_features) == 1:
        axes = [axes]

    for ax, feat in zip(axes, clinical_features):
        ax.set_facecolor("#161b22")
        sns.boxplot(data=df, x=target_col, y=feat, ax=ax,
                   palette=["#3fb950","#f78166"])
        ax.set_title(feat, color="#e6edf3", fontsize=11)
        ax.set_xlabel("Target", color="#8b949e")
        ax.set_xticklabels(["No Disease","Disease"], fontsize=8)

    plt.tight_layout()
    plt.savefig("chart_04_clinical_features.png", dpi=120, bbox_inches="tight", facecolor="#0d1117")
    plt.show()
    print("✅ Saved: chart_04_clinical_features.png")


# ── STEP 5: Data Preprocessing ────────────────────────────────
print("\n" + "=" * 65)
print("  STEP 5: DATA PREPROCESSING")
print("=" * 65)

X = df.drop(columns=[target_col])
y = df[target_col]

# Train/Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"\nTrain samples: {len(X_train)}  |  Test samples: {len(X_test)}")

# Feature Scaling (important for Logistic Regression & Neural Network)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)
print("✅ Features scaled using StandardScaler")


# ── STEP 6: MODEL BUILDING + HYPERPARAMETER TUNING ───────────
print("\n" + "=" * 65)
print("  STEP 6: MODEL BUILDING & HYPERPARAMETER TUNING")
print("=" * 65)

results = {}
best_models = {}

# ── 6A: Logistic Regression (GridSearchCV) ───────────────────
print("\n🔧 Tuning Logistic Regression (GridSearchCV)...")
lr_params = {
    "C"       : [0.01, 0.1, 1, 10, 100],
    "penalty" : ["l1", "l2"],
    "solver"  : ["liblinear"],
}
lr_grid = GridSearchCV(LogisticRegression(max_iter=1000, random_state=42),
                       lr_params, cv=5, scoring="roc_auc", n_jobs=-1)
lr_grid.fit(X_train_scaled, y_train)
best_models["Logistic Regression"] = lr_grid.best_estimator_
print(f"   Best params: {lr_grid.best_params_}")
print(f"   Best CV ROC-AUC: {lr_grid.best_score_:.4f}")

# ── 6B: Decision Tree (GridSearchCV) ──────────────────────────
print("\n🔧 Tuning Decision Tree (GridSearchCV)...")
dt_params = {
    "max_depth"        : [3, 5, 7, 10, None],
    "min_samples_split": [2, 5, 10],
    "criterion"        : ["gini", "entropy"],
}
dt_grid = GridSearchCV(DecisionTreeClassifier(random_state=42),
                       dt_params, cv=5, scoring="roc_auc", n_jobs=-1)
dt_grid.fit(X_train, y_train)
best_models["Decision Tree"] = dt_grid.best_estimator_
print(f"   Best params: {dt_grid.best_params_}")
print(f"   Best CV ROC-AUC: {dt_grid.best_score_:.4f}")

# ── 6C: Random Forest (RandomizedSearchCV) ────────────────────
print("\n🔧 Tuning Random Forest (RandomizedSearchCV)...")
rf_params = {
    "n_estimators"     : [50, 100, 150, 200],
    "max_depth"        : [5, 10, 15, None],
    "min_samples_split": [2, 5, 10],
    "max_features"     : ["sqrt", "log2"],
}
rf_random = RandomizedSearchCV(RandomForestClassifier(random_state=42),
                               rf_params, n_iter=20, cv=5, scoring="roc_auc",
                               n_jobs=-1, random_state=42)
rf_random.fit(X_train, y_train)
best_models["Random Forest"] = rf_random.best_estimator_
print(f"   Best params: {rf_random.best_params_}")
print(f"   Best CV ROC-AUC: {rf_random.best_score_:.4f}")

# ── 6D: Neural Network (Feedforward) ──────────────────────────
print("\n🔧 Building Feedforward Neural Network...")
try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers

    tf.random.set_seed(42)

    nn_model = keras.Sequential([
        layers.Input(shape=(X_train_scaled.shape[1],)),
        layers.Dense(32, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(16, activation="relu"),
        layers.Dropout(0.2),
        layers.Dense(1, activation="sigmoid"),
    ], name="Heart_Disease_NN")

    nn_model.compile(optimizer="adam", loss="binary_crossentropy",
                     metrics=["accuracy"])

    history = nn_model.fit(
        X_train_scaled, y_train,
        validation_split=0.15,
        epochs=60, batch_size=16, verbose=0
    )
    best_models["Neural Network"] = nn_model
    print(f"   ✅ Neural Network trained for 60 epochs")
    print(f"   Final train accuracy: {history.history['accuracy'][-1]:.4f}")
    print(f"   Final val accuracy  : {history.history['val_accuracy'][-1]:.4f}")
    HAS_NN = True
except ImportError:
    print("   ⚠️  TensorFlow not installed. Skipping Neural Network.")
    print("   Install with: pip install tensorflow")
    HAS_NN = False


# ── STEP 7: MODEL EVALUATION ──────────────────────────────────
print("\n" + "=" * 65)
print("  STEP 7: MODEL EVALUATION & COMPARISON")
print("=" * 65)

def evaluate_model(name, model, X_te, y_te, is_nn=False):
    """Evaluate a model and return metrics dict."""
    if is_nn:
        y_prob = model.predict(X_te, verbose=0).flatten()
        y_pred = (y_prob > 0.5).astype(int)
    else:
        y_pred = model.predict(X_te)
        y_prob = model.predict_proba(X_te)[:, 1]

    metrics = {
        "Accuracy"  : accuracy_score(y_te, y_pred),
        "Precision" : precision_score(y_te, y_pred, zero_division=0),
        "Recall"    : recall_score(y_te, y_pred, zero_division=0),
        "F1-Score"  : f1_score(y_te, y_pred, zero_division=0),
        "ROC-AUC"   : roc_auc_score(y_te, y_prob),
    }
    return metrics, y_pred, y_prob


print("\n📊 Evaluating all models on test set...\n")
all_predictions = {}

for name, model in best_models.items():
    is_nn = (name == "Neural Network")
    X_te  = X_test_scaled if (is_nn or name == "Logistic Regression") else X_test
    metrics, y_pred, y_prob = evaluate_model(name, model, X_te, y_test, is_nn)
    results[name] = metrics
    all_predictions[name] = (y_pred, y_prob)

    print(f"── {name} ──")
    for k, v in metrics.items():
        print(f"   {k:<10}: {v:.4f}")
    print()

# Results comparison table
results_df = pd.DataFrame(results).T.round(4)
print("\n📋 Model Comparison Table:")
print(results_df.to_string())


# ── 7A: Model Comparison Chart ────────────────────────────────
print("\n📊 Generating: Model Comparison chart...")
fig, ax = plt.subplots(figsize=(11, 6))
fig.patch.set_facecolor("#0d1117")
ax.set_facecolor("#161b22")

metrics_to_plot = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]
x = np.arange(len(metrics_to_plot))
width = 0.8 / len(results_df)

for i, (model_name, row) in enumerate(results_df.iterrows()):
    offset = (i - len(results_df)/2) * width + width/2
    bars = ax.bar(x + offset, [row[m] for m in metrics_to_plot], width,
                 label=model_name, color=COLORS[i % len(COLORS)])

ax.set_xticks(x)
ax.set_xticklabels(metrics_to_plot, color="#e6edf3")
ax.set_ylabel("Score", color="#8b949e")
ax.set_title("Model Performance Comparison", color="#e6edf3", fontsize=14, fontweight="bold")
ax.legend(facecolor="#21262d", labelcolor="#e6edf3", loc="lower right")
ax.set_ylim(0, 1.15)
plt.tight_layout()
plt.savefig("chart_05_model_comparison.png", dpi=120, bbox_inches="tight", facecolor="#0d1117")
plt.show()
print("✅ Saved: chart_05_model_comparison.png")


# ── 7B: ROC Curves ─────────────────────────────────────────────
print("\n📊 Generating: ROC Curves chart...")
fig, ax = plt.subplots(figsize=(8, 7))
fig.patch.set_facecolor("#0d1117")
ax.set_facecolor("#161b22")

for i, (name, (y_pred, y_prob)) in enumerate(all_predictions.items()):
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    auc = results[name]["ROC-AUC"]
    ax.plot(fpr, tpr, color=COLORS[i % len(COLORS)], linewidth=2,
           label=f"{name} (AUC={auc:.3f})")

ax.plot([0,1], [0,1], linestyle="--", color="#8b949e", linewidth=1, label="Random Guess")
ax.set_xlabel("False Positive Rate", color="#8b949e")
ax.set_ylabel("True Positive Rate", color="#8b949e")
ax.set_title("ROC Curves — All Models", color="#e6edf3", fontsize=13, fontweight="bold")
ax.legend(facecolor="#21262d", labelcolor="#e6edf3", loc="lower right")
plt.tight_layout()
plt.savefig("chart_06_roc_curves.png", dpi=120, bbox_inches="tight", facecolor="#0d1117")
plt.show()
print("✅ Saved: chart_06_roc_curves.png")


# ── 7C: Confusion Matrices ────────────────────────────────────
print("\n📊 Generating: Confusion Matrices chart...")
n_models = len(all_predictions)
fig, axes = plt.subplots(1, n_models, figsize=(4.5*n_models, 4))
fig.patch.set_facecolor("#0d1117")
fig.suptitle("Confusion Matrices — All Models", fontsize=14, fontweight="bold", color="#e6edf3")
if n_models == 1:
    axes = [axes]

for ax, (name, (y_pred, y_prob)) in zip(axes, all_predictions.items()):
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
               xticklabels=["No Disease","Disease"],
               yticklabels=["No Disease","Disease"],
               annot_kws={"color":"#0d1117","fontweight":"bold"}, cbar=False)
    ax.set_title(name, color="#e6edf3", fontsize=10)
    ax.set_xlabel("Predicted", color="#8b949e")
    ax.set_ylabel("Actual", color="#8b949e")

plt.tight_layout()
plt.savefig("chart_07_confusion_matrices.png", dpi=120, bbox_inches="tight", facecolor="#0d1117")
plt.show()
print("✅ Saved: chart_07_confusion_matrices.png")


# ── STEP 8: FEATURE IMPORTANCE ────────────────────────────────
print("\n" + "=" * 65)
print("  STEP 8: FEATURE IMPORTANCE ANALYSIS")
print("=" * 65)

print("\n📊 Generating: Feature Importance chart...")
rf_model = best_models["Random Forest"]
importance_df = pd.DataFrame({
    "Feature"   : X.columns,
    "Importance": rf_model.feature_importances_
}).sort_values("Importance", ascending=False)

print("\n🔑 Top Contributing Factors (Random Forest):")
print(importance_df.to_string(index=False))

fig, ax = plt.subplots(figsize=(9, 6))
fig.patch.set_facecolor("#0d1117")
ax.set_facecolor("#161b22")
bars = ax.barh(importance_df["Feature"][::-1], importance_df["Importance"][::-1],
              color="#58a6ff", edgecolor="#0d1117")
ax.set_title("Feature Importance — Random Forest", color="#e6edf3", fontsize=13, fontweight="bold")
ax.set_xlabel("Importance Score", color="#8b949e")
plt.tight_layout()
plt.savefig("chart_08_feature_importance.png", dpi=120, bbox_inches="tight", facecolor="#0d1117")
plt.show()
print("✅ Saved: chart_08_feature_importance.png")


# ── STEP 9: SAVE BEST MODEL FOR DEPLOYMENT ───────────────────
print("\n" + "=" * 65)
print("  STEP 9: SAVING MODELS FOR DEPLOYMENT")
print("=" * 65)

# Determine overall best model by ROC-AUC
best_model_name = results_df["ROC-AUC"].idxmax()
print(f"\n🏆 Best performing model: {best_model_name}")
print(f"   ROC-AUC: {results_df.loc[best_model_name, 'ROC-AUC']:.4f}")

# Save Random Forest (most reliable for deployment) + scaler + feature names
joblib.dump(best_models["Random Forest"], "heart_disease_model.pkl")
joblib.dump(scaler, "scaler.pkl")
joblib.dump(list(X.columns), "feature_names.pkl")
print("\n✅ Saved: heart_disease_model.pkl  (Random Forest — used in web app)")
print("✅ Saved: scaler.pkl")
print("✅ Saved: feature_names.pkl")

if HAS_NN:
    best_models["Neural Network"].save("heart_disease_nn.keras")
    print("✅ Saved: heart_disease_nn.keras")


# ── STEP 10: FINAL SUMMARY REPORT ────────────────────────────
print("\n" + "=" * 65)
print("  📋 FINAL SUMMARY REPORT")
print("=" * 65)

print(f"""
  Project  : Heart Disease Prediction Using ML Classification Models

  ── Dataset ──────────────────────────────────────
  Total Records     : {len(df)}
  Features          : {X.shape[1]}
  Class Balance     : {df[target_col].value_counts(normalize=True).round(3).to_dict()}

  ── Models Trained & Tuned ───────────────────────
  1. Logistic Regression  (GridSearchCV)
  2. Decision Tree        (GridSearchCV)
  3. Random Forest        (RandomizedSearchCV)
  4. Neural Network       (Feedforward, {'trained' if HAS_NN else 'skipped - install tensorflow'})

  ── Best Model ────────────────────────────────────
  Winner   : {best_model_name}
  Accuracy : {results_df.loc[best_model_name, 'Accuracy']:.4f}
  ROC-AUC  : {results_df.loc[best_model_name, 'ROC-AUC']:.4f}
  F1-Score : {results_df.loc[best_model_name, 'F1-Score']:.4f}

  ── Top 3 Risk Factors ───────────────────────────
{importance_df.head(3).to_string(index=False)}
""")

print("=" * 65)
print("🎉 Pipeline complete! All charts and models saved.")
print("   Run 'python app.py' to launch the prediction web app!")
print("=" * 65)
