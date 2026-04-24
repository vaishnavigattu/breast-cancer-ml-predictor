# 🎗️ Breast Cancer Prediction

A machine learning project to predict whether a breast tumor is **malignant or benign** using Logistic Regression and Support Vector Machine (SVM) models.

---

## 📌 About the Project

Breast cancer is one of the most common cancers worldwide. Early and accurate diagnosis is critical for effective treatment. This project builds a classification system using the **Wisconsin Breast Cancer Dataset** to support early diagnosis with high accuracy.

---

## 🛠️ Tech Stack

| Category | Tools |
|---|---|
| Language | Python 3.x |
| ML Models | Logistic Regression, SVM (RBF Kernel) |
| Libraries | Scikit-learn, Pandas, NumPy, Matplotlib, Seaborn |
| Dataset | sklearn built-in Wisconsin Breast Cancer Dataset |

---

## 📊 Dataset

- **Source:** `sklearn.datasets.load_breast_cancer()`
- **Samples:** 569 (212 Malignant, 357 Benign)
- **Features:** 30 numeric features (radius, texture, perimeter, area, smoothness, etc.)
- **Target:** 0 = Malignant, 1 = Benign

---

## ⚙️ Project Pipeline

```
Load Dataset
    ↓
Preprocessing (Handle nulls, Feature Engineering)
    ↓
Feature Selection (SelectKBest — Top 15 features)
    ↓
Train-Test Split (80/20)
    ↓
Feature Scaling (StandardScaler)
    ↓
Model Training (Logistic Regression + SVM)
    ↓
Evaluation (Accuracy, Classification Report, ROC-AUC)
    ↓
Visualization (Confusion Matrix, ROC Curve, Feature Importance)
```

---

## 🔬 Feature Engineering

Two new ratio-based features were added to improve model reliability:
- `mean_radius_texture_ratio` = mean radius / mean texture
- `mean_area_smoothness_ratio` = mean area / mean smoothness

---

## 📈 Results

| Model | Accuracy |
|---|---|
| Logistic Regression | ~97% |
| SVM (RBF Kernel) | ~98% |

---

## 📉 Visualizations

The project generates the following plots saved as `breast_cancer_results.png`:
- Class Distribution
- Confusion Matrix (LR & SVM)
- ROC Curves Comparison
- Model Accuracy Comparison
- Top 10 Feature Importance Scores

---

## 🚀 How to Run

### 1. Clone the Repository
```bash
git clone https://github.com/YOUR_USERNAME/breast-cancer-prediction.git
cd breast-cancer-prediction
```

### 2. Install Dependencies
```bash
pip install numpy pandas matplotlib seaborn scikit-learn
```

### 3. Run the Project
```bash
python breast_cancer_prediction.py
```

---

## 📁 Project Structure

```
breast-cancer-prediction/
│
├── breast_cancer_prediction.py   # Main Python script
├── breast_cancer_results.png     # Output visualization (auto-generated)
└── README.md                     # Project documentation
```

---

## 👩‍💻 Author

**Vaishnavi Gattu**  
B.Tech CSE | Malla Reddy University, Hyderabad  
📧 vaishnavigattu1234@gmail.com
