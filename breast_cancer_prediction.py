# ============================================================
# Breast Cancer Prediction
# Models: Logistic Regression + SVM
# Dataset: sklearn built-in Wisconsin Breast Cancer Dataset
# Author: Vaishnavi Gattu
# ============================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_curve, auc
from sklearn.feature_selection import SelectKBest, f_classif
import warnings
warnings.filterwarnings('ignore')


def add_engineered_features(df):
    """Add engineered features to a dataframe. Works on both full df and single-row input."""
    df = df.copy()
    df['mean_radius_texture_ratio'] = df['mean radius'] / (df['mean texture'] + 1e-5)
    df['mean_area_smoothness_ratio'] = df['mean area'] / (df['mean smoothness'] + 1e-5)
    return df


def train_model():
    data = load_breast_cancer()
    # FIX: build df cleanly, add engineered features ONCE, then define X
    df = pd.DataFrame(data.data, columns=data.feature_names)
    df = add_engineered_features(df)
    df['target'] = data.target

    X = df.drop('target', axis=1)
    y = df['target']

    # FIX: store the FULL column list BEFORE selection so predict() can reindex correctly
    all_feature_names = list(X.columns)

    selector = SelectKBest(score_func=f_classif, k=15)
    X_selected = selector.fit_transform(X, y)

    X_train, X_test, y_train, y_test = train_test_split(
        X_selected, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    model = LogisticRegression(max_iter=1000, random_state=42)
    model.fit(X_train, y_train)

    # FIX: return all_feature_names (full list) so predict() works correctly
    return model, scaler, selector, all_feature_names


def predict(model, scaler, selector, all_feature_names, input_data):
    """
    input_data: dict with keys = raw feature names (30 sklearn features, no engineered ones needed).
    Engineered features are computed internally.
    """
    df = pd.DataFrame([input_data])

    # FIX: compute engineered features the same way as training
    df = add_engineered_features(df)

    # FIX: reindex to full feature list (not selected list) — selector.transform handles selection
    df = df.reindex(columns=all_feature_names, fill_value=0)

    X_selected = selector.transform(df.values)
    X_scaled = scaler.transform(X_selected)

    pred = model.predict(X_scaled)[0]
    prob = model.predict_proba(X_scaled)[0]

    return pred, prob


if __name__ == "__main__":
    data = load_breast_cancer()
    df_raw = pd.DataFrame(data.data, columns=data.feature_names)
    df = add_engineered_features(df_raw)
    df['target'] = data.target

    print("=" * 55)
    print("       BREAST CANCER PREDICTION SYSTEM")
    print("=" * 55)
    print(f"\nDataset Shape   : {df.shape}")
    print(f"Malignant (0)   : {(df['target'] == 0).sum()}")
    print(f"Benign    (1)   : {(df['target'] == 1).sum()}")
    print(f"Missing Values  : {df.isnull().sum().sum()}")

    X = df.drop('target', axis=1)
    y = df['target']
    all_feature_names = list(X.columns)

    selector = SelectKBest(score_func=f_classif, k=15)
    X_selected = selector.fit_transform(X, y)

    X_train, X_test, y_train, y_test = train_test_split(
        X_selected, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    lr_model = LogisticRegression(max_iter=1000, random_state=42)
    lr_model.fit(X_train, y_train)
    lr_pred = lr_model.predict(X_test)
    lr_acc = accuracy_score(y_test, lr_pred)

    svm_model = SVC(kernel='rbf', probability=True, random_state=42)
    svm_model.fit(X_train, y_train)
    svm_pred = svm_model.predict(X_test)
    svm_acc = accuracy_score(y_test, svm_pred)

    print("\n" + "=" * 55)
    print("                  MODEL RESULTS")
    print("=" * 55)
    print(f"\n📌 Logistic Regression Accuracy : {lr_acc * 100:.2f}%")
    print(f"📌 SVM Accuracy                 : {svm_acc * 100:.2f}%")

    plt.figure(figsize=(6, 4))
    models = ['Logistic Regression', 'SVM']
    accuracies = [lr_acc * 100, svm_acc * 100]
    plt.bar(models, accuracies, color=['steelblue', 'tomato'])
    plt.ylabel("Accuracy (%)")
    plt.ylim(90, 100)
    plt.title("Model Comparison")
    plt.tight_layout()
    plt.savefig("breast_cancer_results.png")
    plt.show()

    print("\n✅ Plot saved as 'breast_cancer_results.png'")
    print("✅ Project Complete!")