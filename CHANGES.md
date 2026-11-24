# What changed in this project and why

- **Date:** 2026-11-24
- **Starting point:** commit `f143f6c`
- **Made with:** Claude Code
- **Files changed:** `decision.ipynb`, `tree.png`, `README.md`

## Short version

The model code worked, but the labels in the Kaggle file are reversed: `target = 1` means healthy and `target = 0` means heart disease. The accuracy is still 80.3%, but the model detects 71.4% of sick patients, not 87.9%.

## Results before and after

Same 61 test patients, same depth-3 tree.

| | Before (reversed labels) | After (correct labels) |
|---|:-:|:-:|
| Test accuracy | 80.3% | 80.3% |
| Disease recall | 87.9% (29/33) | **71.4% (20/28)** |
| Specificity | 71.4% (20/28) | **87.9% (29/33)** |
| Sick patients missed (FN) | 4 | **8** |
| False alarms (FP) | 8 | **4** |
| Cross-validated accuracy, all 302 patients | not measured | 79.5% ± 6.7% |
| Cross-validated disease recall, all 302 patients | not measured | 70.6% ± 11.1% |

The conclusion changed too. The old README said the model "leans toward caution". In fact it misses 8 of 28 sick patients, so it is too weak for screening.

## How the reversed labels were found

1. **The tree made no medical sense.** Patients with `ca` > 0.5 and `oldpeak` > 1.95 were classified as "No disease".
2. **The averages were backwards.** The group with `target = 0` had higher `ca` (1.17 vs 0.34), higher `oldpeak` (1.59 vs 0.59) and more exercise angina (55% vs 14%).
3. **The original data confirmed it.** All 302 patients were matched to the UCI Cleveland file: every `target = 0` patient is diseased there (138), and every `target = 1` patient is healthy (164).

Code to repeat step 3 (run it in the project folder; it needs internet):

```python
import pandas as pd

columns = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg", "thalach",
           "exang", "oldpeak", "slope", "ca", "thal", "num"]
url = ("https://archive.ics.uci.edu/ml/machine-learning-databases/"
       "heart-disease/processed.cleveland.data")

uci = pd.read_csv(url, header=None, names=columns, na_values="?")
kaggle = pd.read_csv("heart.csv").drop_duplicates()

key = ["age", "sex", "trestbps", "chol", "fbs", "thalach", "exang", "oldpeak"]
both = kaggle.merge(uci, on=key, suffixes=("_kaggle", "_uci"))

print("Matched patients:", len(both))
print(pd.crosstab(both["target"], both["num"] > 0))   # num > 0 means disease
```

## Changes in `decision.ipynb`

| Change | Why |
|---|---|
| Added `df["target"] = 1 - df["target"]` after removing duplicates | Makes 1 = disease and 0 = healthy. |
| Added an `assert` after it | Running the cell twice would reverse the labels again. Now it stops with a message. |
| Counted `ca = 4` (4 patients) and `thal = 0` (2 patients) | They are missing values in the UCI data, but `isnull()` cannot see them. The 6 patients were kept. |
| Changed `stratify=y` to `stratify=1 - y` | Keeps the same 61 test patients as before, so the label fix is the only change. |
| Added 10-fold cross-validation (10 repeats) on the training set | The depth should not be chosen by looking at the test set. |
| Added a feature importance cell | Section 5 of the README needed these values. |
| Turned the import list at the top from a text cell into a code cell | As text, it did not run. |
| Wrote all headings and explanations in Arabic and fixed the typos | They mixed Arabic and English. |

The notebook was then run from top to bottom with no errors, which also regenerated `tree.png` with the correct class names.

## Changes in `README.md`

| Section | Change |
|---|---|
| Header | Explained the target, filled in the library versions and put each line in a list item. |
| 1. Summary | Corrected recall and added the cross-validation results. |
| 2. Cleaning | Corrected the class counts; explained the label fix, the split and the hidden missing values. |
| 3. Depth | Updated the table, added the cross-validation table and rewrote the reason for choosing depth 3. |
| 4. Evaluation | Corrected the confusion matrix, the metrics and the medical meaning. |
| 5. Interpretation | Filled in (it was empty): root, splits, importance, rules and medical meaning. |
| 6. Limitations | Replaced "no cross-validation" with the measured variation and added the missed patients. |
| 7. Conclusion | Rewritten for the corrected results. |

## What stayed the same

- The dataset file `heart.csv`, the removal of duplicates and the 80/20 split.
- The model: `DecisionTreeClassifier(max_depth=3, random_state=42)`.
- The splits of the depth-3 tree and the feature importances. Only the class names are swapped.

## Questions you may be asked

**Why did accuracy not change?** Swapping the two class names does not change which predictions are right. It changes which class is called "disease", so recall and specificity swap.

**Why not use `stratify=y`?** After the flip it selects a different test set, which gives 82.0% accuracy and 82.1% recall. Choosing that split because it scores better would be cherry-picking.

**Why did test accuracy change at depths 2 and 4?** Some leaves are exact ties. scikit-learn gives a tie to the first class (0), which used to be the sick group and is now the healthy group. Depth 2 went from 65.6% to 63.9%, and depth 4 from 72.1% to 77.0%.

**Is depth 3 clearly the best?** Not clearly. It has the best cross-validated accuracy on the training set (79.8%), but depth 1 is close (78.0%) and detects more sick patients (76.9% recall against 70.7%).

## Still open

- **Low recall:** nothing was done to improve it. Class weights or a lower decision threshold could be tested.
- **Hidden missing values:** the 6 patients were kept. Without them, cross-validation on depth 3 gives 78.9% accuracy and 71.6% recall.
