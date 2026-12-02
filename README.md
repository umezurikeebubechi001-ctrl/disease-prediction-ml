# Multi-Disease Prediction from Medical Data

An end-to-end machine learning pipeline and interactive **Streamlit** web application that predicts patient risk across three clinical datasets: **Heart Disease**, **Diabetes**, and **Breast Cancer**.

## Objective
Apply structured medical data cleaning, leakage-free preprocessing, **SMOTE** class balancing, and **5-fold `GridSearchCV`** hyperparameter tuning to compare **Logistic Regression**, **SVM**, **Random Forest**, and **XGBoost** across all three diseases.

## Datasets
| Disease | Source | Patients | Features | Target (`1` = Disease) |
| :--- | :--- | :---: | :---: | :---: |
| **Heart Disease** | [Kaggle — Heart Failure Prediction](https://www.kaggle.com/datasets/fedesoriano/heart-failure-prediction) | 918 | 11 raw (15 encoded) | 508 Positive / 410 Negative |
| **Diabetes** | [Kaggle — Pima Indians Diabetes (UCI)](https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database) | 768 | 8 | 268 Positive / 500 Negative |
| **Breast Cancer** | [Kaggle — Breast Cancer Wisconsin (UCI)](https://www.kaggle.com/datasets/uciml/breast-cancer-wisconsin-data) | 569 | 30 | 212 Malignant / 357 Benign |

## Clinical Cleaning & Leakage-Free Pipeline
1. **Clinical Outlier Handling:** Converted biologically impossible `0` lab readings into `NaN` rather than treating them as valid measurements—catching **172** zero `Cholesterol` and **1** zero `RestingBP` entries in Heart Disease, plus **374** `Insulin`, **227** `SkinThickness`, **35** `BloodPressure`, **11** `BMI`, and **5** `Glucose` zeros in Diabetes.
2. **Schema Standardization:** Removed non-predictive `id` and trailing empty columns from Breast Cancer and mapped `M`/`B` to `1`/`0` so `1 = Disease Detected` consistently across all three datasets.
3. **Leakage-Free `ImbPipeline`:** Performed an 80/20 stratified train-test split first, then wrapped `SimpleImputer(strategy="median")` → `StandardScaler()` → `SMOTE()` → `Model` inside each cross-validation fold so test patients remained completely unseen.

## Tuned Model Comparison (Test Set Results)

### Winning Model per Disease (Selected by ROC-AUC)
| Disease | Winning Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Heart Disease** | **Logistic Regression** (`C=0.1`) | 88.59% | 91.75% | 87.25% | 0.8945 | **0.9329** |
| **Diabetes** | **XGBoost** (`lr=0.05, depth=3, n=100`) | 72.73% | 58.33% | **77.78%** | 0.6667 | **0.8148** |
| **Breast Cancer** | **Random Forest** (`depth=5, n=100`) | 97.37% | **100.0%** | 92.86% | 0.9630 | **0.9980** |

### Full 4-Algorithm Benchmark Across All 3 Diseases
| Disease | Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Heart Disease | **Logistic Regression** | **0.8859** | **0.9175** | **0.8725** | **0.8945** | **0.9329** |
| Heart Disease | XGBoost | 0.8804 | 0.9082 | 0.8725 | 0.8900 | 0.9328 |
| Heart Disease | SVM | 0.8587 | 0.9043 | 0.8333 | 0.8673 | 0.9319 |
| Heart Disease | Random Forest | 0.8533 | 0.8866 | 0.8431 | 0.8643 | 0.9272 |
| Diabetes | **XGBoost** | **0.7273** | 0.5833 | **0.7778** | **0.6667** | **0.8148** |
| Diabetes | Random Forest | 0.7208 | 0.5753 | 0.7778 | 0.6614 | 0.8143 |
| Diabetes | Logistic Regression | 0.7143 | 0.5833 | 0.6481 | 0.6140 | 0.8081 |
| Diabetes | SVM | 0.7273 | **0.5968** | 0.6852 | 0.6379 | 0.8061 |
| Breast Cancer | **Random Forest** | **0.9737** | **1.0000** | 0.9286 | 0.9630 | **0.9980** |
| Breast Cancer | XGBoost | 0.9649 | 1.0000 | 0.9048 | 0.9500 | 0.9937 |
| Breast Cancer | Logistic Regression | 0.9737 | 0.9756 | **0.9524** | **0.9639** | 0.9927 |
| Breast Cancer | SVM | 0.9737 | 0.9756 | 0.9524 | 0.9639 | 0.9815 |

**Key Takeaways:**
- **No single algorithm dominates every clinical dataset:** Regularized Logistic Regression edged out XGBoost on Heart Disease (`0.9329` vs. `0.9328`), XGBoost led on Diabetes (`0.8148`), and Random Forest achieved `0.9980` ROC-AUC with `100%` precision on Breast Cancer.
- **Clinical sensitivity focus:** Applying SMOTE inside the training folds boosted Diabetes recall to **77.78%** (XGBoost & Random Forest), reducing missed diabetic cases on an imbalanced dataset.

## Visual Results

### Class Distribution & SMOTE Balancing
![Class Balance](figures/01_class_balance.png)
![SMOTE Comparison](figures/02_smote_comparison.png)

### ROC-AUC Curves (All 4 Tuned Models)
![ROC-AUC Curves](figures/03_roc_auc_curves.png)

### Confusion Matrices (Winning Model per Disease)
![Confusion Matrices](figures/04_confusion_matrices.png)

## Project Structure

```text
disease-prediction-ml/
├── data/
│   ├── heart.csv
│   ├── diabetes.csv
│   └── breast_cancer.csv
├── figures/
│   ├── 01_class_balance.png
│   ├── 02_smote_comparison.png
│   ├── 03_roc_auc_curves.png
│   └── 04_confusion_matrices.png
├── models/
│   ├── heart_model.joblib
│   ├── diabetes_model.joblib
│   └── cancer_model.joblib
├── notebooks/
│   └── disease_prediction.ipynb
├── app.py
├── .gitignore
├── requirements.txt
└── README.md
```

## How to Run Locally

```bash
# 1. Clone the repository
git clone [https://github.com/umezurikeebubechi001-ctrl/disease-prediction-ml.git](https://github.com/umezurikeebubechi001-ctrl/disease-prediction-ml.git)
cd disease-prediction-ml

# 2. Create and activate a virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 3. Install dependencies
pip install -r requirements.txt

# 4. Launch the interactive Streamlit web app
streamlit run app.py
```

> **Educational Disclaimer:** This project is built for machine learning education and portfolio demonstration only and is not intended for real-world clinical diagnosis.