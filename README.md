# Heart Disease Decision Tree Classifier — University ML Mini Project

This repository contains an end-to-end Machine Learning mini-project applying a **Decision Tree Classifier** to the Kaggle "Heart Disease Dataset" (`johnsmith88`), focusing on real computations, data leakage prevention, hyperparameter optimization, and medical interpretability.

## 📁 Project Structure

```
Decision-Tree-analysis/
├── heart.csv               # Raw Kaggle Heart Disease dataset (1,025 rows)
├── analysis.py             # Complete, well-commented analysis script (runs end-to-end)
├── results.md              # Detailed project report with tables, rules, and analysis
├── README.md               # Project overview and instructions
└── outputs/                # High-resolution generated charts and visualizations
    ├── histograms.png          # Distribution of all clinical features
    ├── correlation_heatmap.png # Feature correlation matrix
    ├── class_balance.png       # Class distribution in raw dataset
    ├── confusion_matrix.png    # Test set confusion matrix (Tuned Tree)
    ├── tree.png                # Pruned Decision Tree diagram
    └── feature_importance.png  # Feature importance ranking
```

## 🚀 How to Run

1. Ensure Python (3.9+) is installed.
2. Install dependencies:
   ```bash
   pip install pandas numpy matplotlib seaborn scikit-learn
   ```
3. Run the end-to-end analysis:
   ```bash
   python analysis.py
   ```
4. All metrics will be printed to the terminal, and all visual artifacts will be saved in `./outputs/`.
5. Full results and clinical interpretations are documented in [`results.md`](./results.md).

## 📊 Key Results at a Glance

- **Duplicate rows removed:** 723 (70.54% of dataset)
- **Final cohort size:** 302 unique patients (Train: 241, Test: 61)
- **Unpruned Tree:** Train Accuracy: 100.00% | Test Accuracy: 80.33% (19.67% Overfitting gap)
- **Tuned Tree (`criterion='entropy', max_depth=3, min_samples_leaf=3`):**
  - Train Accuracy: 83.82%
  - 5-Fold CV Accuracy: **81.32%**
  - Holdout Test Accuracy: 77.05%
  - **Disease Recall (Sensitivity): 87.88%** (29 of 33 heart disease cases detected)
- **Top 3 Features:** Chest Pain Type (`cp`, 46.5%), Thalassemia (`thal`, 16.9%), Number of Major Vessels (`ca`, 12.9%).
