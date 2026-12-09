# Heart Disease Classification Mini-Project: Decision Tree Analysis

- **Dataset:** Heart Disease Dataset ([link from Kaggle](https://www.kaggle.com/datasets/johnsmith88/heart-disease-dataset))
- **Target:** `target` (1 = heart disease present, 0 = healthy, **after correcting the reversed labels of the Kaggle file**, see section 2)
- **Tools:** Python 3.14.7, scikit-learn 1.9.1, pandas 3.0.6, matplotlib 3.11.2
- **Random state:** 42

## 1. Summary

This project builds an interpretable Decision Tree classifier to predict heart disease. After removing duplicate rows (70.5% of the raw data) and correcting the reversed target, a tree limited to depth 3 reached **80.3% test accuracy** and **71.4% recall** on heart disease patients, detecting 20 of 28 cases in the test set. Repeated 10-fold cross-validation gives a similar picture: 79.5% accuracy and 70.6% disease recall.

## 2. Data Exploration and Cleaning

- **Original shape:** 1,025 rows, 14 columns
- **Missing values:** `isnull()` finds none, but 6 patients have hidden ones: `ca = 4` (4 patients) and `thal = 0` (2 patients) are codes that replace missing values in the original UCI data. These patients were kept; without them, cross-validation changes little (78.9% accuracy, 71.6% disease recall).
- **Duplicate rows:** 723 (70.5%). This version of the dataset repeats the Cleveland cohort many times.
- **Cleaned shape:** 302 unique patients
- **Class balance (cleaned):** healthy 164 (54.3%), disease 138 (45.7%)
- **Split:** 80% train (241), 20% test (61), stratified by `target`, `random_state=42`
  - Train: 110 disease / 131 healthy
  - Test: 28 disease / 33 healthy

**Why duplicates were removed:** identical rows can fall into both training and test sets (data leakage), letting the model memorize patients and inflating the accuracy.

**Why the target was reversed (`target = 1 - target`):** the Kaggle file codes healthy patients as 1 and sick patients as 0. We matched its 302 unique patients to the original UCI Cleveland data (`processed.cleveland.data`) on `age`, `sex`, `trestbps`, `chol`, `fbs`, `thalach`, `exang` and `oldpeak`, and every patient matched:

| Kaggle `target` | Diseased in UCI | Healthy in UCI |
|:-:|:-:|:-:|
| 0 | 138 | 0 |
| 1 | 0 | 164 |

The averages agree: the patients coded 0 have higher `ca` (1.17 vs 0.34), higher `oldpeak` (1.59 vs 0.59) and more exercise angina (55% vs 14%).

**Same test patients:** the split uses `stratify=1 - y` so that it selects the same 61 test patients as before the correction. The label fix is then the only change.

## 3. Effect of Tree Depth (Overfitting Analysis)

| max_depth | Train accuracy | Test accuracy | Gap |
|:-:|:-:|:-:|:-:|
| 1 | 0.784 | 0.656 | 0.128 |
| 2 | 0.784 | 0.639 | 0.145 |
| **3** | **0.859** | **0.803** | **0.056** |
| 4 | 0.871 | 0.770 | 0.101 |
| 5 | 0.942 | 0.770 | 0.171 |
| 8 | 0.996 | 0.787 | 0.209 |
| None | 1.000 | 0.803 | 0.197 |

**Interpretation:**
- **Depths 1–2:** the model is too simple (underfitting). The second level does not improve training accuracy, and one of its leaves is an exact 23/23 tie.
- **Depth 3:** the best balance, with the smallest train–test gap (0.056).
- **Depth 4 to None:** training accuracy climbs to 100% (memorization) while test accuracy does not improve, and the gap widens to about 0.2 (overfitting).
- **Important note:** the unpruned tree reached the same test accuracy (0.803) as depth 3. Pruning therefore did not raise test accuracy. Its benefit is a much smaller gap and a far simpler, more interpretable tree.

**Choosing the depth:** the test set must not be used to choose `max_depth`, so the depths were compared with 10-fold cross-validation (10 repeats) on the training set only.

| max_depth | CV accuracy (mean ± std) | CV disease recall |
|:-:|:-:|:-:|
| 1 | 0.780 ± 0.095 | 0.769 |
| 2 | 0.732 ± 0.092 | 0.600 |
| **3** | **0.798 ± 0.102** | **0.707** |
| 4 | 0.776 ± 0.093 | 0.698 |
| 5 | 0.778 ± 0.094 | 0.728 |
| 8 | 0.770 ± 0.096 | 0.753 |
| None | 0.772 ± 0.098 | 0.755 |

**Selected model:** `DecisionTreeClassifier(max_depth=3, random_state=42)`, because it has the highest cross-validated accuracy and the smallest train–test gap. Its lead is small compared with the variation between folds (about 0.10), and depth 1 and the deepest trees detect more sick patients (recall 0.75 to 0.77), so depth 3 is the best choice for accuracy but not for recall.

## 4. Test Set Evaluation (61 patients)

### 4.1 Confusion Matrix

| | Predicted healthy (0) | Predicted disease (1) |
|---|:-:|:-:|
| **Actual healthy (0)** | 29 (TN) | 4 (FP) |
| **Actual disease (1)** | 8 (FN) | 20 (TP) |

### 4.2 Metrics

| Metric | Healthy (0) | Disease (1) |
|---|:-:|:-:|
| Precision | 0.78 | 0.83 |
| Recall | 0.88 | **0.71** |
| F1-score | 0.83 | 0.77 |
| Support | 33 | 28 |

- **Overall accuracy:** 80.3% (49/61)
- **Sensitivity (disease recall):** 71.4% (20/28)
- **Specificity (healthy recall):** 87.9% (29/33)
- **Macro-average F1:** 0.80

### 4.3 Medical Significance

In screening, a **false negative** (FN = 8) means a sick patient is sent home untreated, which is the most serious error. A **false positive** (FP = 4) usually leads only to additional tests. The model makes the serious error more often: it misses 8 of 28 sick patients (28.6%), and its disease recall (0.71) is lower than its healthy recall (0.88). In this form it is too weak for screening, where missing fewer patients matters more than avoiding false alarms.

## 5. Tree Interpretation and Feature Importance

- **Root node:** `cp <= 0.5` (asymptomatic patients on one side, any type of chest pain on the other).
- **Second-level splits:** `thal <= 2.5` for asymptomatic patients, `ca <= 0.5` for patients with chest pain.
- **Feature importance:** `cp` 0.561, `ca` 0.180, `thal` 0.153, `oldpeak` 0.084, `thalach` 0.021. The other eight features are not used by the tree (importance 0).

**Rules of the tree** (the last column counts the training patients in the leaf who belong to the predicted class):

| `cp` | Second test | Third test | Prediction | Correct in training |
|:-:|---|---|---|:-:|
| 0 | `thal` ≤ 2 | `ca` = 0 | Healthy | 21/29 |
| 0 | `thal` ≤ 2 | `ca` ≥ 1 | Disease | 15/17 |
| 0 | `thal` = 3 | `oldpeak` ≤ 0.45 | Disease | 13/17 |
| 0 | `thal` = 3 | `oldpeak` > 0.45 | Disease | 49/49 |
| 1–3 | `ca` = 0 | `thalach` ≤ 160.5 | Healthy | 31/39 |
| 1–3 | `ca` = 0 | `thalach` > 160.5 | Healthy | 47/48 |
| 1–3 | `ca` ≥ 1 | `oldpeak` ≤ 1.95 | Healthy | 26/37 |
| 1–3 | `ca` ≥ 1 | `oldpeak` > 1.95 | Disease | 5/5 |

**Medical meaning:**
- **`cp` (chest pain type):** 0 = asymptomatic, 1 = atypical angina, 2 = non-anginal pain, 3 = typical angina. In this sample 104 of 143 asymptomatic patients are sick. This does not mean that having no pain is dangerous in general: these patients had already been referred to a hospital for heart tests.
- **`ca`:** number of major vessels (0–3) coloured by fluoroscopy. Patients with `ca` ≥ 1 are more often sick.
- **`thal` (thallium test):** 1 = fixed defect, 2 = normal, 3 = reversible defect. In this sample 89 of 117 patients with a reversible defect are sick.
- **`oldpeak`:** ST depression caused by exercise compared with rest. Higher values are linked to disease.
- **`thalach`:** maximum heart rate reached. Both leaves of this split predict healthy, but the group with the higher heart rate is purer (47/48 against 31/39).

![Decision Tree](tree.png)

## 6. Limitations

1. **Small dataset:** only 302 patients, and 61 in the test set. One extra error changes disease recall by about 3.6% and accuracy by about 1.6%, so the numbers are approximate and depend partly on the random split.
2. **Variation between splits:** section 4 comes from a single split of 61 patients. Cross-validation on all 302 patients gives 79.5% ± 6.7% accuracy and 70.6% ± 11.1% disease recall (± is the standard deviation between folds).
3. **Missed patients:** about 3 in 10 sick patients are not detected, which is the main weakness of the model.
4. **Historical, male-dominated sample:** the Cleveland cohort is from the 1980s and mostly male, so it may not generalize to other populations.
5. **Academic use only:** this model is a classroom demonstration and must not be used for real diagnosis.

## 7. Conclusion

After removing duplicates and correcting the reversed target, a depth-3 Decision Tree gives an interpretable classifier with 80.3% accuracy, but it detects only 71.4% of sick patients, so it is not suitable for screening as it is. The depth experiment clearly demonstrates overfitting: deeper trees memorize the training data without improving test performance.

## 8. Pruning and Hyperparameter Tuning

To improve the Decision Tree without leaking the test set, we applied **cost-complexity pruning (`ccp_alpha`)** and **`GridSearchCV`** (`criterion`, `max_depth`, `min_samples_split`, `min_samples_leaf`, `ccp_alpha`) strictly on `X_train` (241 patients), then compared models using 10×10 `RepeatedStratifiedKFold` and the 61-patient test set:

| Model | Depth / Leaves | CV Train Acc / Recall / AUC | CV All (302) Acc / Recall / AUC | Test Acc / Recall / FN / FP |
|---|:-:|:-:|:-:|:-:|
| Baseline (`max_depth=3, gini`) | 3 / 8 | 0.798 / 0.707 / 0.810 | 0.795 / 0.706 / 0.839 | **0.803** / 0.714 / 8 / **4** |
| Tuned F1/Acc (`ccp_alpha=0.014, gini, max_depth=4`) | 4 / **7** | 0.799 / 0.756 / 0.830 | 0.793 / 0.710 / 0.818 | 0.754 / 0.714 / 8 / 7 |
| Tuned Recall (`entropy, min_samples_leaf=8`) | 7 / 17 | 0.803 / **0.783** / **0.845** | 0.788 / 0.752 / **0.864** | 0.705 / **0.750** / **7** / 11 |
| Tuned ROC-AUC (`entropy, max_depth=3, ccp_alpha=0.014`) | 3 / 8 | **0.806** / 0.695 / 0.836 | **0.807** / **0.754** / 0.844 | 0.770 / 0.643 / 10 / **4** |

- **Cleaner tree with `ccp_alpha=0.014` (`tree_tuned.png`):** pruning removed redundant splits (`thalach`, `oldpeak` under `cp=0, thal=3`) and added `exang <= 0.5` at depth 4, shrinking the tree from 8 leaves to 7 while raising CV recall (+4.9%) and CV ROC-AUC (+2.0%) on `X_train`.
- **Single-tree ceiling:** hyperparameter tuning and pruning improve cross-validated `ROC-AUC` and `Recall`, while the single 61-patient test split fluctuates (`0.705–0.803` accuracy), reflecting the variance of a single tree on 302 rows.

![Tuned Decision Tree](tree_tuned.png)