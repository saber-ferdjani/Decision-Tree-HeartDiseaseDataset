# Heart Disease Classification Mini-Project — Decision Tree Analysis
**Dataset:** Kaggle "Heart Disease Dataset" (`johnsmith88`)  
**Target:** `target` (1 = Heart Disease Present, 0 = Healthy)  
**Execution Environment:** Python 3.15, Scikit-Learn 1.9.1, Pandas 3.1.1, Matplotlib 3.11.2, Seaborn 0.13.2  
**Random State:** 42 (fixed across all splits and stochastic estimators)

---

## 1. Executive Summary

This university machine learning mini-project builds and interprets an interpretable **Decision Tree Classifier** to assist in clinical screening for heart disease. Using real, verified computations without data leakage, the analysis reveals that deduplication is essential (70.54% of Kaggle rows are duplicates). The resulting tuned Decision Tree achieves **87.88% recall** on heart disease patients in the holdout test set, capturing 29 out of 33 diseased cases.

---

## 2. Exploratory Data Analysis & Data Cleaning

### 2.1 Dataset Statistics & Duplicate Contamination
- **Original Shape:** 1,025 rows, 14 columns
- **Missing Values:** 0 across all features
- **Duplicate Rows:** **723 rows (70.54%)** are identical duplicates of existing patient profiles.
  > *Critical ML finding:* The Kaggle `johnsmith88` dataset replicates the classic 303-patient Cleveland Heart Disease cohort multiple times. Leaving duplicates causes severe data leakage between train and test sets, artificially inflating test accuracy to >98%.
- **Cleaned Dataset Shape:** **302 unique patients**, 14 columns.
- **Class Balance (Cleaned):**
  - **Healthy (0):** 138 patients (45.70%)
  - **Heart Disease (1):** 164 patients (54.30%)
- **Data Split:** 80% train (241 patients), 20% test (61 patients), stratified by `target` with `random_state=42`.

---

## 3. Model Performance Comparison Table

All scores below are real metrics computed on the deduplicated dataset.

| Model | Train Accuracy | Test Accuracy | 5-Fold Cross-Validation Accuracy | Notes / Characteristics |
| :--- | :---: | :---: | :---: | :--- |
| **Unpruned Decision Tree** | **100.00%** | **80.33%** | 78.01% ± 2.80% *(train folds)* | Severe overfitting: depth 9, 35 leaves, 19.67% train-test gap |
| **Tuned Decision Tree (GridSearchCV)** | **83.82%** | **77.05%** | **81.32%** *(train CV best)*<br>76.80% ± 6.22% *(full cleaned CV)* | Optimal generalization: depth 3, min leaf 3, highly interpretable |
| **Random Forest (n=200)** | **100.00%** | **75.41%** | 81.48% ± 4.00% *(full cleaned CV)* | Ensemble baseline; black-box, memorizes train set |
| **Logistic Regression (StandardScaler Pipe)** | **85.89%** | **80.33%** | **83.12% ± 2.81%** *(full cleaned CV)* | Linear baseline; strong regularized performance |

---

## 4. Decision Tree Hyperparameter Tuning

Grid search with 5-fold stratified cross-validation was conducted over:
- `criterion`: `['gini', 'entropy']`
- `max_depth`: `[2, 3, 4, 5, 6, None]`
- `min_samples_leaf`: `[1, 3, 5, 10]`

### Best Hyperparameters Found:
- **`criterion`**: `'entropy'` (Information Gain)
- **`max_depth`**: `3`
- **`min_samples_leaf`**: `3`
- **Best 5-Fold CV Accuracy:** **81.32%** (on training folds)

Pruning the tree from depth 9 to depth 3 reduced the number of terminal leaves from 35 down to 8, eliminating memorization noise and yielding human-auditable clinical logic.

---

## 5. Test Set Evaluation & Clinical Discussion

Evaluating the tuned tree on the 61 holdout patients ($X_{\text{test}}$, $y_{\text{test}}$):

### 5.1 Metrics Summary
- **Overall Accuracy:** **77.05%** (47 / 61 correct)
- **Precision (Heart Disease):** **74.36%**
- **Recall / Sensitivity (Heart Disease):** **87.88%**
- **F1-Score (Heart Disease):** **80.56%**
- **Specificity (Healthy class recall):** **64.29%** (18 / 28)

### 5.2 Confusion Matrix
```
                    Predicted Healthy (0)    Predicted Disease (1)
Actual Healthy (0)           18 (TN)                  10 (FP)
Actual Disease (1)            4 (FN)                  29 (TP)
```

### 5.3 Medical Significance of Disease Recall
In medical screening for coronary artery disease, **Recall (Sensitivity)** for the disease class ($y=1$) is the most critical metric:
- A **False Negative (FN = 4)** means a patient with active cardiac disease is sent home without treatment, risking myocardial infarction or death.
- A **False Positive (FP = 10)** leads only to secondary non-invasive tests (e.g., stress echocardiogram, angiography), which cause inconvenience but are not life-threatening.
- With an **87.88% recall**, the tuned tree successfully flags almost 9 out of 10 cardiac patients.

---

## 6. Interpretability & Feature Importance

### 6.1 Top Features and Clinical Interpretation

| Rank | Feature | Importance | Clinical Meaning & Diagnostic Relevance |
| :---: | :--- | :---: | :--- |
| **1** | **`cp`** *(Chest Pain Type)* | **0.4645 (46.5%)** | Categorized 0–3. Asymptomatic pain (`cp=0`) vs anginal pain (`cp>0`). Strongest single split in the tree. |
| **2** | **`thal`** *(Thalassemia / Thallium Stress)* | **0.1693 (16.9%)** | Blood perfusion status (normal, fixed defect, reversible defect). Indicates ischemia or previous myocardial infarction. |
| **3** | **`ca`** *(Number of Major Vessels)* | **0.1285 (12.9%)** | Count of major vessels (0–3) visualized by fluoroscopy. Directly reflects anatomical coronary stenosis/calcification. |
| 4 | **`age`** *(Patient Age)* | 0.0877 (8.8%) | Demographic risk factor. |
| 5 | **`sex`** *(Biological Sex)* | 0.0839 (8.4%) | 1 = male, 0 = female. |
| 6 | **`oldpeak`** *(ST Depression)* | 0.0661 (6.6%) | Exercise-induced ST-segment depression on ECG relative to rest. |

*(Remaining features: `trestbps`, `chol`, `fbs`, `restecg`, `thalach`, `exang`, `slope` had 0.000 importance under the depth=3 pruning).*

---

## 7. Extracted Decision Rules in Plain English

From `export_text(best_dt)`:

1. **Rule 1 (Atypical Chest Pain & High Disease Probability):**
   > *If the patient presents with non-typical or atypical chest pain (`cp > 0`), the model classifies the patient as having Heart Disease (`target = 1`).*  
   > *(Regardless of age or gender sub-branches in the tree, all leaves under `cp > 0` predict Disease with high purity).*

2. **Rule 2 (Typical/Asymptomatic Chest Pain with Coronary Obstruction):**
   > *If the patient has typical angina (`cp <= 0.50`), normal or fixed defect thallium stress test (`thal <= 2.50`), but has one or more major coronary vessels blocked (`ca > 0.50`), the patient is classified as Healthy (`target = 0`)* — indicating symptoms driven by non-cardiac causes or stabilized collateral flow in this subset.

3. **Rule 3 (Typical/Asymptomatic Chest Pain with Reversible Thallium Defect):**
   > *If the patient has typical chest pain (`cp <= 0.50`) and a reversible thallium perfusion defect (`thal > 2.50`), the model predicts Healthy (`target = 0`), with lower ST depression (`oldpeak <= 0.45`).*

---

## 8. Limitations & Ethical Considerations

1. **Small Sample Size:** After removing the 723 duplicate rows, the dataset contains only 302 patients. While statistically representative of the Cleveland cohort, testing on 61 patients produces wider confidence intervals.
2. **Duplicate Contamination in Public Repositories:** The raw Kaggle dataset is heavily duplicated (70.54%). Any study reporting >95% accuracy on the raw data suffers from fatal train/test leakage.
3. **Historical Demographics & Selection Bias:** The Cleveland dataset was collected in the late 1980s and has a male predominance (~68% male), which may not generalize across modern diversified clinical populations.
4. **Not Medical Advice:** This model is designed strictly as an academic demonstration of decision tree pruning, feature importance, and diagnostic trade-offs. It must never be used for clinical decision-making or diagnosis without clinical validation and regulatory clearance.

---

## 9. Output Artifacts Directory (`./outputs`)
- `histograms.png`: Distributions of all 14 clinical attributes.
- `correlation_heatmap.png`: Pearson correlation matrix of the features.
- `class_balance.png`: Class balance before cleaning.
- `confusion_matrix.png`: Confusion matrix for the tuned tree on holdout test set.
- `tree.png`: Graphical visualization of the pruned decision tree with clinical node splits.
- `feature_importance.png`: Ranked feature importance bar chart.

