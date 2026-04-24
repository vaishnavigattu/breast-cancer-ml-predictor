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
from sklearn.metrics import accuracy_score, confusion_matrix, roc_curve, auc
from sklearn.feature_selection import SelectKBest, f_classif
import warnings
warnings.filterwarnings('ignore')


def add_engineered_features(df):
    """Add engineered features. Works on both full df and single-row input."""
    df = df.copy()
    df['mean_radius_texture_ratio'] = df['mean radius'] / (df['mean texture'] + 1e-5)
    df['mean_area_smoothness_ratio'] = df['mean area'] / (df['mean smoothness'] + 1e-5)
    return df


def train_model():
    data = load_breast_cancer()
    df = pd.DataFrame(data.data, columns=data.feature_names)
    df = add_engineered_features(df)
    df['target'] = data.target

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

    model = LogisticRegression(max_iter=1000, random_state=42)
    model.fit(X_train, y_train)

    return model, scaler, selector, all_feature_names


def predict(model, scaler, selector, all_feature_names, input_data):
    """
    input_data: dict with keys = raw feature names (30 sklearn features).
    Engineered features are computed internally.
    """
    df = pd.DataFrame([input_data])
    df = add_engineered_features(df)
    df = df.reindex(columns=all_feature_names, fill_value=0)

    X_selected = selector.transform(df.values)
    X_scaled = scaler.transform(X_selected)

    pred = model.predict(X_scaled)[0]
    prob = model.predict_proba(X_scaled)[0]

    return pred, prob


if __name__ == "__main__":
    # ── Load Dataset ──────────────────────────────────────────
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

    # ── Preprocessing ─────────────────────────────────────────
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

    # ── Model Training ────────────────────────────────────────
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

    # ── ROC Curves ────────────────────────────────────────────
    lr_probs = lr_model.predict_proba(X_test)[:, 1]
    svm_probs = svm_model.predict_proba(X_test)[:, 1]

    lr_fpr, lr_tpr, _ = roc_curve(y_test, lr_probs)
    svm_fpr, svm_tpr, _ = roc_curve(y_test, svm_probs)
    lr_auc = auc(lr_fpr, lr_tpr)
    svm_auc = auc(svm_fpr, svm_tpr)

    # ── Feature Importance ───────────────────────────────────
    scores = selector.scores_
    feature_names_all = list(X.columns)
    top_indices = np.argsort(scores)[::-1][:10]
    top_features = [feature_names_all[i] for i in top_indices]
    top_scores = [scores[i] for i in top_indices]

    # ── Full Visualization (matches breast_cancer_results.png) ─
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle("Breast Cancer Prediction — Model Analysis", fontsize=16, fontweight='bold')

    # 1. Class Distribution
    ax = axes[0, 0]
    counts = [212, 357]
    bars = ax.bar(['Malignant', 'Benign'], counts, color=['#e74c3c', '#2ecc71'])
    ax.set_title('Class Distribution')
    ax.set_ylabel('Count')
    for bar, count in zip(bars, counts):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5,
                str(count), ha='center', fontweight='bold')

    # 2. Confusion Matrix - LR
    ax = axes[0, 1]
    cm_lr = confusion_matrix(y_test, lr_pred)
    sns.heatmap(cm_lr, annot=True, fmt='d', cmap='Blues', ax=ax,
                xticklabels=['Malignant', 'Benign'],
                yticklabels=['Malignant', 'Benign'])
    ax.set_title(f'Confusion Matrix\nLogistic Regression ({lr_acc*100:.1f}%)')
    ax.set_ylabel('Actual')
    ax.set_xlabel('Predicted')

    # 3. Confusion Matrix - SVM
    ax = axes[0, 2]
    cm_svm = confusion_matrix(y_test, svm_pred)
    sns.heatmap(cm_svm, annot=True, fmt='d', cmap='Oranges', ax=ax,
                xticklabels=['Malignant', 'Benign'],
                yticklabels=['Malignant', 'Benign'])
    ax.set_title(f'Confusion Matrix\nSVM ({svm_acc*100:.1f}%)')
    ax.set_ylabel('Actual')
    ax.set_xlabel('Predicted')

    # 4. ROC Curves
    ax = axes[1, 0]
    ax.plot(lr_fpr, lr_tpr, color='blue', label=f'LR (AUC = {lr_auc:.3f})')
    ax.plot(svm_fpr, svm_tpr, color='orange', label=f'SVM (AUC = {svm_auc:.3f})')
    ax.plot([0, 1], [0, 1], 'k--')
    ax.set_title('ROC Curves Comparison')
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.legend()

    # 5. Model Accuracy Comparison
    ax = axes[1, 1]
    bars = ax.bar(['Logistic Regression', 'SVM'],
                  [lr_acc * 100, svm_acc * 100],
                  color=['#3498db', '#e67e22'])
    ax.set_title('Model Accuracy Comparison')
    ax.set_ylabel('Accuracy (%)')
    ax.set_ylim(90, 100)
    for bar, acc in zip(bars, [lr_acc * 100, svm_acc * 100]):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                f'{acc:.2f}%', ha='center', fontweight='bold')

    # 6. Top 10 Feature Importance
    ax = axes[1, 2]
    ax.barh(top_features[::-1], top_scores[::-1], color='mediumpurple')
    ax.set_title('Top 10 Feature Importance Scores')
    ax.set_xlabel('F-Score')

    plt.tight_layout()
    plt.savefig("breast_cancer_results.png", dpi=150, bbox_inches='tight')
    plt.show()

    print("\n✅ Plot saved as 'breast_cancer_results.png'")
    print("✅ Project Complete!")
