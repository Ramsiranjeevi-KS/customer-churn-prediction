import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
    average_precision_score
)

from imblearn.over_sampling import SMOTE

import warnings
warnings.filterwarnings("ignore")

# =====================================================
# LOAD DATASET
# =====================================================

dataset = pd.read_csv(r"d:\archive (3)\customer_churn_dataset-testing-master.csv")

print("Dataset Loaded Successfully")
print(f"Shape: {dataset.shape}")

# =====================================================
# BASIC DATA ANALYSIS
# =====================================================

print("\n--- First 5 Rows ---")
print(dataset.head())

print("\n--- Dataset Info ---")
print(dataset.info())

print("\n--- Missing Values ---")
print(dataset.isnull().sum())

print("\n--- Duplicate Rows ---")
print(dataset.duplicated().sum())

print("\n--- Class Distribution (Churn) ---")
print(dataset["Churn"].value_counts())
print(dataset["Churn"].value_counts(normalize=True).round(3))  # % distribution

# =====================================================
# HANDLE MISSING VALUES
# =====================================================

# Fill numeric columns with median
num_cols = dataset.select_dtypes(include=np.number).columns.tolist()
for col in num_cols:
    dataset[col].fillna(dataset[col].median(), inplace=True)

# Fill categorical columns with mode
cat_cols = dataset.select_dtypes(include="object").columns.tolist()
for col in cat_cols:
    dataset[col].fillna(dataset[col].mode()[0], inplace=True)

print("\nMissing values after handling:", dataset.isnull().sum().sum())

# =====================================================
# EDA
# =====================================================

# Churn Distribution
plt.figure(figsize=(6, 4))
sns.countplot(x="Churn", data=dataset)
plt.title("Churn Distribution")
plt.tight_layout()
plt.show()

# Age Distribution
plt.figure(figsize=(8, 4))
sns.histplot(dataset["Age"], bins=20, kde=True)
plt.title("Age Distribution")
plt.tight_layout()
plt.show()

# Correlation Heatmap
plt.figure(figsize=(12, 8))
sns.heatmap(
    dataset.select_dtypes(include=np.number).corr(),
    annot=True,
    fmt=".2f",
    cmap="coolwarm"
)
plt.title("Correlation Heatmap")
plt.tight_layout()
plt.show()

# Boxplot - Payment Delay vs Churn
plt.figure(figsize=(8, 4))
sns.boxplot(x="Churn", y="Payment Delay", data=dataset)
plt.title("Payment Delay vs Churn")
plt.tight_layout()
plt.show()

# =====================================================
# ENCODING  (OneHotEncoder for multi-class columns)
# =====================================================

# Binary column - simple map
dataset["Gender"] = dataset["Gender"].map({"Male": 1, "Female": 0})

# Multi-class columns - OneHot encoding (correct approach)
dataset = pd.get_dummies(
    dataset,
    columns=["Subscription Type", "Contract Length"],
    drop_first=True
)

print("\nShape after encoding:", dataset.shape)
print("Columns:", dataset.columns.tolist())

# =====================================================
# FEATURES & TARGET
# =====================================================

X = dataset.drop("Churn", axis=1)
y = dataset["Churn"]

# =====================================================
# TRAIN TEST SPLIT (Stratified - keeps churn ratio)
# =====================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y          # <-- important for imbalanced data
)

print(f"\nTrain size: {X_train.shape}, Test size: {X_test.shape}")

# =====================================================
# HANDLE CLASS IMBALANCE WITH SMOTE
# =====================================================

smote = SMOTE(random_state=42)
X_train_res, y_train_res = smote.fit_resample(X_train, y_train)

print(f"\nAfter SMOTE - Train size: {X_train_res.shape}")
print(pd.Series(y_train_res).value_counts())

# =====================================================
# FEATURE SCALING
# =====================================================

scaler = StandardScaler()
X_train_res = scaler.fit_transform(X_train_res)
X_test_scaled = scaler.transform(X_test)

# =====================================================
# HELPER FUNCTION - Evaluate Model
# =====================================================

def evaluate_model(name, model, X_tr, y_tr, X_te, y_te):
    """Train, evaluate and print full metrics for a model."""

    model.fit(X_tr, y_tr)
    y_pred = model.predict(X_te)
    y_prob = model.predict_proba(X_te)[:, 1]

    acc   = accuracy_score(y_te, y_pred)
    auc   = roc_auc_score(y_te, y_prob)

    # Cross-validation
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(model, X_tr, y_tr, cv=cv, scoring="roc_auc")

    print(f"\n{'='*50}")
    print(f"  {name}")
    print(f"{'='*50}")
    print(f"  Accuracy      : {acc:.4f}")
    print(f"  ROC-AUC       : {auc:.4f}")
    print(f"  CV ROC-AUC    : {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
    print(f"\n{classification_report(y_te, y_pred)}")

    # Confusion Matrix
    cm = confusion_matrix(y_te, y_pred)
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.title(f"Confusion Matrix - {name}")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.show()

    return model, y_pred, y_prob, acc, auc

# =====================================================
# LOGISTIC REGRESSION
# =====================================================

lr = LogisticRegression(
    max_iter=1000,
    class_weight="balanced",   # handles imbalance
    random_state=42
)

lr_model, lr_pred, lr_prob, lr_acc, lr_auc = evaluate_model(
    "Logistic Regression",
    lr,
    X_train_res, y_train_res,
    X_test_scaled, y_test
)

# =====================================================
# DECISION TREE
# =====================================================

dt = DecisionTreeClassifier(
    max_depth=6,               # prevent overfitting
    class_weight="balanced",
    random_state=42
)

dt_model, dt_pred, dt_prob, dt_acc, dt_auc = evaluate_model(
    "Decision Tree",
    dt,
    X_train_res, y_train_res,
    X_test_scaled, y_test
)

# =====================================================
# RANDOM FOREST
# =====================================================

rf = RandomForestClassifier(
    n_estimators=100,
    max_depth=10,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

rf_model, rf_pred, rf_prob, rf_acc, rf_auc = evaluate_model(
    "Random Forest",
    rf,
    X_train_res, y_train_res,
    X_test_scaled, y_test
)

# =====================================================
# ROC CURVE COMPARISON
# =====================================================

plt.figure(figsize=(8, 6))

for name, prob in [
    ("Logistic Regression", lr_prob),
    ("Decision Tree",       dt_prob),
    ("Random Forest",       rf_prob)
]:
    fpr, tpr, _ = roc_curve(y_test, prob)
    auc = roc_auc_score(y_test, prob)
    plt.plot(fpr, tpr, label=f"{name} (AUC = {auc:.3f})")

plt.plot([0, 1], [0, 1], "k--", label="Random Baseline")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve Comparison")
plt.legend()
plt.tight_layout()
plt.show()

# =====================================================
# PRECISION-RECALL CURVE (better for imbalanced data)
# =====================================================

plt.figure(figsize=(8, 6))

for name, prob in [
    ("Logistic Regression", lr_prob),
    ("Decision Tree",       dt_prob),
    ("Random Forest",       rf_prob)
]:
    precision, recall, _ = precision_recall_curve(y_test, prob)
    plt.plot(recall, precision, label=name)

plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision-Recall Curve")
plt.legend()
plt.tight_layout()
plt.show()

# =====================================================
# MODEL COMPARISON TABLE
# =====================================================

results = pd.DataFrame({
    "Model": [
        "Logistic Regression",
        "Decision Tree",
        "Random Forest"
    ],
    "Accuracy": [lr_acc, dt_acc, rf_acc],
    "ROC-AUC":  [lr_auc, dt_auc, rf_auc]
})

results = results.sort_values("ROC-AUC", ascending=False).reset_index(drop=True)

print("\n--- Model Comparison ---")
print(results.to_string(index=False))

# =====================================================
# FEATURE IMPORTANCE (Random Forest)
# =====================================================

feature_names = X.columns.tolist()

importance_df = pd.DataFrame({
    "Feature":    feature_names,
    "Importance": rf_model.feature_importances_
}).sort_values("Importance", ascending=False)

print("\n--- Top 10 Important Features ---")
print(importance_df.head(10).to_string(index=False))

plt.figure(figsize=(8, 6))
sns.barplot(x="Importance", y="Feature", data=importance_df.head(10))
plt.title("Top 10 Important Features (Random Forest)")
plt.tight_layout()
plt.show()

# =====================================================
# SAVE BEST MODEL
# =====================================================

import joblib

best_model_name = results.iloc[0]["Model"]
print(f"\nBest Model: {best_model_name}")

model_map = {
    "Logistic Regression": lr_model,
    "Decision Tree":       dt_model,
    "Random Forest":       rf_model
}

best_model = model_map[best_model_name]

joblib.dump(best_model, "best_churn_model.pkl")
joblib.dump(scaler,     "scaler.pkl")

print("Model and Scaler saved successfully.")
print("\nDone!")
