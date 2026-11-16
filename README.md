# Heart Disease Classification Mini-Project: Decision Tree Analysis

**Dataset:** Heart Disease Dataset (Kaggle)
**Target:** `target` (1 = heart disease present, 0 = healthy)
**Tools:** Python, scikit-learn, pandas, matplotlib *(write your own versions)*
**Random state:** 42

## 1. Summary

This project builds an interpretable Decision Tree classifier to predict heart disease. After removing duplicate rows (70.5% of the raw data), a tree pruned to depth 3 reached **80.3% test accuracy** and **87.9% recall** on heart disease patients, detecting 29 of 33 cases in the test set.

## 2. Data Exploration and Cleaning

- **Original shape:** 1,025 rows, 14 columns
- **Missing values:** none
- **Duplicate rows:** 723 (70.5%). This version of the dataset repeats the Cleveland cohort many times.
- **Cleaned shape:** 302 unique patients
- **Class balance (cleaned):** healthy 138 (45.7%), disease 164 (54.3%)
- **Split:** 80% train (241), 20% test (61), stratified by `target`, `random_state=42`
  - Train: 131 disease / 110 healthy
  - Test: 33 disease / 28 healthy

**Why duplicates were removed:** identical rows can fall into both training and test sets (data leakage), letting the model memorize patients and inflating the accuracy.

## 3. Effect of Tree Depth (Overfitting Analysis)

| max_depth | Train accuracy | Test accuracy | Gap |
|:-:|:-:|:-:|:-:|
| 1 | 0.784 | 0.656 | 0.128 |
| 2 | 0.784 | 0.656 | 0.128 |
| **3** | **0.859** | **0.803** | **0.056** |
| 4 | 0.871 | 0.721 | 0.150 |
| 5 | 0.942 | 0.770 | 0.172 |
| 8 | 0.996 | 0.787 | 0.209 |
| None | 1.000 | 0.803 | 0.197 |

**Interpretation:**
- **Depths 1–2:** the model is too simple (underfitting). The second level added nothing, so the results are identical.
- **Depth 3:** the best balance, with the smallest train–test gap (0.056).
- **Depth 4 to None:** training accuracy climbs to 100% (memorization) while test accuracy does not improve, and the gap widens to about 0.2 (overfitting).
- **Important note:** the unpruned tree reached the same test accuracy (0.803) as depth 3. Pruning therefore did not raise test accuracy. Its benefit is a much smaller gap and a far simpler, more interpretable tree.

**Selected model:** `DecisionTreeClassifier(max_depth=3, random_state=42)`, because it has the smallest gap and is the simplest tree among those reaching the highest test accuracy.

## 4. Test Set Evaluation (61 patients)

### 4.1 Confusion Matrix

| | Predicted healthy (0) | Predicted disease (1) |
|---|:-:|:-:|
| **Actual healthy (0)** | 20 (TN) | 8 (FP) |
| **Actual disease (1)** | 4 (FN) | 29 (TP) |

### 4.2 Metrics

| Metric | Healthy (0) | Disease (1) |
|---|:-:|:-:|
| Precision | 0.83 | 0.78 |
| Recall | 0.71 | **0.88** |
| F1-score | 0.77 | 0.83 |
| Support | 28 | 33 |

- **Overall accuracy:** 80.3% (49/61)
- **Sensitivity (disease recall):** 87.9% (29/33)
- **Specificity (healthy recall):** 71.4% (20/28)
- **Macro-average F1:** 0.80

### 4.3 Medical Significance

In screening, a **false negative** (FN = 4) means a sick patient is sent home untreated, which is the most serious error. A **false positive** (FP = 8) usually leads only to additional tests. The model leans toward caution: disease recall (0.88) is higher than healthy recall (0.71). This is acceptable for screening, though the 8 false alarms mean extra follow-up testing.

## 5. Tree Interpretation and Feature Importance

`[TO FILL: after running plot_tree and model.feature_importances_]`

- Root node feature and its threshold: ______
- Second-level splits: ______
- Top features by importance (with values): ______
- Medical meaning of each top feature (e.g., `cp` = chest pain type, `ca` = number of major vessels, `thal` = thallium test result, `oldpeak` = ST depression).

![Decision Tree](tree.png)

## 6. Limitations

1. **Small dataset:** only 302 patients, and 61 in the test set. One extra error changes recall by about 3% and accuracy by about 1.6%, so the numbers are approximate and depend partly on the random split.
2. **Single split:** results come from one train/test split with no cross-validation, so they may change with a different `random_state`.
3. **Historical, male-dominated sample:** the Cleveland cohort is from the 1980s and mostly male, so it may not generalize to other populations.
4. **Academic use only:** this model is a classroom demonstration and must not be used for real diagnosis.

## 7. Conclusion

After removing duplicates, a depth-3 Decision Tree gives a reasonable, interpretable classifier (80.3% accuracy, 87.9% disease recall). The depth experiment clearly demonstrates overfitting: deeper trees memorize the training data without improving test performance.