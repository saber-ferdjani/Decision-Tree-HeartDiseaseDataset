"""
Heart Disease Dataset - Decision Tree Classification Mini-Project
Author: AI Pair Programmer & Student
Date: 2026-11-09
Dataset: Kaggle "Heart Disease Dataset" (johnsmith88)
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold, cross_val_score
from sklearn.tree import DecisionTreeClassifier, plot_tree, export_text
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# ---------------------------------------------------------------------------
# Setup and Configuration
# ---------------------------------------------------------------------------
RANDOM_STATE = 42
OUTPUT_DIR = "./outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)
plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')

print("=" * 80)
print("HEART DISEASE DECISION TREE ANALYSIS - UNIVERSITY ML MINI PROJECT")
print("=" * 80)

# ---------------------------------------------------------------------------
# 1. Load and Explore the Data
# ---------------------------------------------------------------------------
print("\n[STEP 1] Loading and Exploring the Dataset...")
df = pd.read_csv("heart.csv")

print(f"\n1.1 Dataset Shape: {df.shape[0]} rows, {df.shape[1]} columns")

print("\n1.2 Data Types:")
print(df.dtypes)

print("\n1.3 Missing Values per column:")
missing_vals = df.isnull().sum()
print(missing_vals)
print(f"Total missing values: {missing_vals.sum()}")

num_duplicates = df.duplicated().sum()
print(f"\n1.4 Number of Duplicate Rows: {num_duplicates} (out of {len(df)} total rows, {num_duplicates / len(df) * 100:.2f}%)")

print("\n1.5 Class Balance (Target Column: 1 = Disease, 0 = Healthy):")
target_counts = df['target'].value_counts()
target_props = df['target'].value_counts(normalize=True) * 100
for val in [0, 1]:
    name = "Healthy (0)" if val == 0 else "Heart Disease (1)"
    print(f"  {name}: {target_counts.get(val, 0)} ({target_props.get(val, 0):.2f}%)")

# Save Plots
# Plot 1: Histograms of all features
plt.figure(figsize=(16, 12))
df.hist(bins=15, figsize=(16, 12), color='steelblue', edgecolor='black', grid=True)
plt.suptitle("Distribution of Features (Raw Dataset)", fontsize=16, y=1.02)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "histograms.png"), dpi=300, bbox_inches='tight')
plt.close('all')
print("  Saved: ./outputs/histograms.png")

# Plot 2: Correlation Heatmap
plt.figure(figsize=(12, 10))
corr_matrix = df.corr()
mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap='coolwarm', vmin=-1, vmax=1,
            mask=mask, linewidths=0.5, cbar_kws={'label': 'Pearson Correlation'})
plt.title("Correlation Heatmap", fontsize=16, pad=15)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "correlation_heatmap.png"), dpi=300, bbox_inches='tight')
plt.close('all')
print("  Saved: ./outputs/correlation_heatmap.png")

# Plot 3: Class Balance Bar Chart
plt.figure(figsize=(6, 5))
palette = ['#2b5c8f', '#d95f02']
ax = sns.countplot(x='target', data=df, hue='target', palette=palette, legend=False)
plt.title("Class Balance in Raw Dataset", fontsize=14, pad=12)
plt.xlabel("Target", fontsize=12)
plt.ylabel("Count", fontsize=12)
plt.xticks([0, 1], ['Healthy (0)', 'Heart Disease (1)'])
for p in ax.patches:
    height = p.get_height()
    ax.annotate(f'{height}\n({height/len(df)*100:.1f}%)',
                (p.get_x() + p.get_width() / 2., height / 2),
                ha='center', va='center', fontsize=11, color='white', fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "class_balance.png"), dpi=300, bbox_inches='tight')
plt.close('all')
print("  Saved: ./outputs/class_balance.png")

# ---------------------------------------------------------------------------
# 2. Data Cleaning: Drop Duplicates
# ---------------------------------------------------------------------------
print("\n[STEP 2] Cleaning Dataset (Dropping Duplicate Rows)...")
rows_before = len(df)
df_clean = df.drop_duplicates().copy()
rows_after = len(df_clean)
dropped_rows = rows_before - rows_after
print(f"Row count before cleaning: {rows_before}")
print(f"Row count after dropping duplicates: {rows_after}")
print(f"Total duplicate rows removed: {dropped_rows} ({dropped_rows / rows_before * 100:.2f}%)")

print("\nCleaned Class Balance:")
clean_counts = df_clean['target'].value_counts()
clean_props = df_clean['target'].value_counts(normalize=True) * 100
for val in [0, 1]:
    name = "Healthy (0)" if val == 0 else "Heart Disease (1)"
    print(f"  {name}: {clean_counts.get(val, 0)} ({clean_props.get(val, 0):.2f}%)")

# ---------------------------------------------------------------------------
# 3. Data Splitting (80/20 Stratified Split)
# ---------------------------------------------------------------------------
print("\n[STEP 3] Splitting Cleaned Dataset (80% Train, 20% Test, random_state=42, Stratified)...")
X = df_clean.drop(columns=['target'])
y = df_clean['target']

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=RANDOM_STATE,
    stratify=y
)

print(f"Training set: X_train shape = {X_train.shape}, y_train counts:\n{y_train.value_counts().to_dict()}")
print(f"Testing set:  X_test shape  = {X_test.shape},  y_test counts:\n{y_test.value_counts().to_dict()}")

# ---------------------------------------------------------------------------
# 4. Model Training and Comparison
# ---------------------------------------------------------------------------
print("\n[STEP 4] Training Models...")

# 4a) Unpruned Decision Tree
print("\n--- 4a) Unpruned DecisionTreeClassifier ---")
dt_unpruned = DecisionTreeClassifier(random_state=RANDOM_STATE)
dt_unpruned.fit(X_train, y_train)

y_train_pred_unpruned = dt_unpruned.predict(X_train)
y_test_pred_unpruned = dt_unpruned.predict(X_test)

train_acc_unpruned = accuracy_score(y_train, y_train_pred_unpruned)
test_acc_unpruned = accuracy_score(y_test, y_test_pred_unpruned)

cv_strat = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
cv_scores_unpruned = cross_val_score(DecisionTreeClassifier(random_state=RANDOM_STATE), X_train, y_train, cv=cv_strat)

print(f"Unpruned Tree Max Depth reached: {dt_unpruned.get_depth()}")
print(f"Unpruned Tree Leaf Count: {dt_unpruned.get_n_leaves()}")
print(f"Train Accuracy: {train_acc_unpruned * 100:.2f}%")
print(f"Test Accuracy:  {test_acc_unpruned * 100:.2f}%")
print(f"5-Fold CV Accuracy on Train: {cv_scores_unpruned.mean() * 100:.2f}% ± {cv_scores_unpruned.std() * 100:.2f}%")
print(f"Overfitting Gap (Train - Test): {(train_acc_unpruned - test_acc_unpruned) * 100:.2f}%")

# 4b) Tuned Tree with GridSearchCV
print("\n--- 4b) Tuned DecisionTreeClassifier (GridSearchCV) ---")
param_grid = {
    'criterion': ['gini', 'entropy'],
    'max_depth': [2, 3, 4, 5, 6, None],
    'min_samples_leaf': [1, 3, 5, 10]
}

grid_search = GridSearchCV(
    estimator=DecisionTreeClassifier(random_state=RANDOM_STATE),
    param_grid=param_grid,
    cv=cv_strat,
    scoring='accuracy',
    n_jobs=-1
)
grid_search.fit(X_train, y_train)

best_dt = grid_search.best_estimator_
best_params = grid_search.best_params_
best_cv_acc = grid_search.best_score_

y_train_pred_tuned = best_dt.predict(X_train)
y_test_pred_tuned = best_dt.predict(X_test)
train_acc_tuned = accuracy_score(y_train, y_train_pred_tuned)
test_acc_tuned = accuracy_score(y_test, y_test_pred_tuned)

print(f"Best Hyperparameters: {best_params}")
print(f"Best 5-Fold CV Accuracy (Train): {best_cv_acc * 100:.2f}%")
print(f"Tuned Tree Train Accuracy:       {train_acc_tuned * 100:.2f}%")
print(f"Tuned Tree Test Accuracy:        {test_acc_tuned * 100:.2f}%")

# 4c) Comparison Models: Random Forest & Logistic Regression
print("\n--- 4c) Comparison Models ---")
rf_clf = RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE)
logreg_pipe = Pipeline([
    ('scaler', StandardScaler()),
    ('logreg', LogisticRegression(random_state=RANDOM_STATE))
])

# 5-fold CV on cleaned data (entire cleaned dataset)
cv_rf_all = cross_val_score(rf_clf, X, y, cv=cv_strat)
cv_lr_all = cross_val_score(logreg_pipe, X, y, cv=cv_strat)
cv_dt_all = cross_val_score(DecisionTreeClassifier(**best_params, random_state=RANDOM_STATE), X, y, cv=cv_strat)

# Also train on train set and test on test set for direct comparison
rf_clf.fit(X_train, y_train)
logreg_pipe.fit(X_train, y_train)

train_acc_rf = accuracy_score(y_train, rf_clf.predict(X_train))
test_acc_rf = accuracy_score(y_test, rf_clf.predict(X_test))

train_acc_lr = accuracy_score(y_train, logreg_pipe.predict(X_train))
test_acc_lr = accuracy_score(y_test, logreg_pipe.predict(X_test))

print(f"RandomForest (n=200):")
print(f"  Cleaned Data 5-Fold CV: {cv_rf_all.mean()*100:.2f}% ± {cv_rf_all.std()*100:.2f}%")
print(f"  Train Acc: {train_acc_rf*100:.2f}%, Test Acc: {test_acc_rf*100:.2f}%")

print(f"LogisticRegression (Pipeline with StandardScaler):")
print(f"  Cleaned Data 5-Fold CV: {cv_lr_all.mean()*100:.2f}% ± {cv_lr_all.std()*100:.2f}%")
print(f"  Train Acc: {train_acc_lr*100:.2f}%, Test Acc: {test_acc_lr*100:.2f}%")

print(f"Tuned Decision Tree on Cleaned Data 5-Fold CV:")
print(f"  Cleaned Data 5-Fold CV: {cv_dt_all.mean()*100:.2f}% ± {cv_dt_all.std()*100:.2f}%")

# ---------------------------------------------------------------------------
# 5. Evaluate Tuned Tree on Test Set
# ---------------------------------------------------------------------------
print("\n[STEP 5] Evaluating Tuned Decision Tree on Test Set...")
test_precision = precision_score(y_test, y_test_pred_tuned)
test_recall = recall_score(y_test, y_test_pred_tuned)
test_f1 = f1_score(y_test, y_test_pred_tuned)

print(f"Test Accuracy:  {test_acc_tuned * 100:.2f}%")
print(f"Test Precision: {test_precision * 100:.2f}%")
print(f"Test Recall:    {test_recall * 100:.2f}%")
print(f"Test F1-Score:  {test_f1 * 100:.2f}%")

print("\nFull Classification Report:")
clf_rep = classification_report(y_test, y_test_pred_tuned, target_names=['Healthy (0)', 'Heart Disease (1)'], digits=4)
print(clf_rep)

cm = confusion_matrix(y_test, y_test_pred_tuned)
print("Confusion Matrix:")
print(cm)
tn, fp, fn, tp = cm.ravel()
print(f"TN={tn}, FP={fp}, FN={fn}, TP={tp}")
print(f"Disease Recall (Sensitivity, TP/(TP+FN)): {tp / (tp + fn) * 100:.2f}%")
print(f"False Negatives (patients with disease missed): {fn}")

# Save Confusion Matrix Plot
plt.figure(figsize=(6, 5))
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Healthy (0)', 'Disease (1)'])
disp.plot(cmap='Blues', values_format='d', ax=plt.gca())
plt.title("Confusion Matrix - Tuned Decision Tree", fontsize=14, pad=12)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "confusion_matrix.png"), dpi=300, bbox_inches='tight')
plt.close('all')
print("  Saved: ./outputs/confusion_matrix.png")

# ---------------------------------------------------------------------------
# 6. Interpretation and Explainability
# ---------------------------------------------------------------------------
print("\n[STEP 6] Model Interpretation...")

# 6a) Save Tree Plot
plt.figure(figsize=(22, 12))
plot_tree(
    best_dt,
    feature_names=list(X.columns),
    class_names=['Healthy', 'Disease'],
    filled=True,
    rounded=True,
    fontsize=11
)
plt.title(f"Tuned Decision Tree Structure (Criterion={best_params['criterion']}, Max Depth={best_params['max_depth']}, Min Samples Leaf={best_params['min_samples_leaf']})", fontsize=16)
plt.tight_layout()
tree_plot_path = os.path.join(OUTPUT_DIR, "tree.png")
plt.savefig(tree_plot_path, dpi=300, bbox_inches='tight')
plt.close('all')
print("  Saved: ./outputs/tree.png")

# 6b) Export Tree Rules
print("\nTree Decision Rules (export_text):")
tree_rules = export_text(best_dt, feature_names=list(X.columns))
print(tree_rules)

# 6c) Feature Importances
importances = best_dt.feature_importances_
feat_df = pd.DataFrame({
    'Feature': X.columns,
    'Importance': importances
}).sort_values(by='Importance', ascending=False)

print("\nFeature Importances:")
print(feat_df.to_string(index=False))

# Save Feature Importance Bar Chart
plt.figure(figsize=(10, 6))
sns.barplot(data=feat_df, x='Importance', y='Feature', hue='Feature', palette='viridis', legend=False)
plt.title("Feature Importance - Tuned Decision Tree", fontsize=14, pad=12)
plt.xlabel("Gini / Information Gain Importance", fontsize=12)
plt.ylabel("Clinical Feature", fontsize=12)
for index, value in enumerate(feat_df['Importance']):
    if value > 0:
        plt.text(value + 0.005, index, f"{value:.3f}", va='center', fontsize=10)
plt.xlim(0, max(feat_df['Importance']) * 1.15)
plt.tight_layout()
feat_imp_path = os.path.join(OUTPUT_DIR, "feature_importance.png")
plt.savefig(feat_imp_path, dpi=300, bbox_inches='tight')
plt.close('all')
print("  Saved: ./outputs/feature_importance.png")

print("\n" + "=" * 80)
print("EXECUTION FINISHED SUCCESSFULLY")
print("=" * 80)

