"""Raw code cells from the original Colab notebook 7006.3.ipynb.

Kept verbatim as the reference implementation. Not imported by the app.
"""


# %% ===== CELL 0 =====
# Mount Google Drive (optional, if you have data stored in Drive)
# from google.colab import drive
# drive.mount('/content/drive')

!pip install lightgbm xgboost pytorch-tabnet torch torch-geometric --quiet

import torch
device = 'cuda' if torch.cuda.is_available() else 'cpu'
if device == 'cuda':
    gpu_name = torch.cuda.get_device_name(0)
else:
    gpu_name = 'CPU'
print(f"Using device: {device} ({gpu_name})")


# %% ===== CELL 1 =====
from google.colab import drive
drive.mount('/content/drive')


# %% ===== CELL 2 =====
#  Required Libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import torch.nn as nn
import torch.optim as optim
import torch_geometric
import torch.nn.functional as F


from pytorch_tabnet.tab_model import TabNetClassifier
from torch_geometric.data import Data
from torch_geometric.nn import GATv2Conv
from collections import defaultdict, Counter
from sklearn.metrics import log_loss
from sklearn.preprocessing import StandardScaler, LabelEncoder, label_binarize
from sklearn.model_selection import GroupKFold, GridSearchCV, StratifiedKFold, cross_val_score,GroupShuffleSplit, train_test_split, GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (accuracy_score, confusion_matrix, classification_report, f1_score,
                            recall_score, roc_auc_score,precision_recall_curve, roc_curve, auc, precision_score
)


# %% ===== CELL 3 =====
DATA_PATH = '/content/drive/MyDrive/STR/google_colab_dataset.csv'
ALLELE_FREQ_FILE ='/content/drive/MyDrive/STR/Population_frequency.csv'  # or "Population_frequency.csv"


# %% ===== CELL 4 =====
df = pd.read_csv(DATA_PATH)
print("Data loaded. Number of pairs:", len(df))
display(df.head(5))  # show first 5 rows
print("\nClass distribution (counts of each relationship type):")
print(df['relationship_type'].value_counts())


# %% ===== CELL 5 =====
# Load dataset
DATA_PATH = '/content/drive/MyDrive/STR/google_colab_dataset.csv'

df = pd.read_csv(DATA_PATH)
print("Data loaded. Number of pairs:", len(df))
display(df.head(5))  # show first 5 rows
print("\nClass distribution (counts of each relationship type):")
print(df['relationship_type'].value_counts())



# %% ===== CELL 6 =====
#  Dataset Structure & Info
print(" Shape:", df.shape)
print("\n Columns:\n", df.columns.tolist())
print("\n Dataset Info:")
df.info()


# %% ===== CELL 7 =====
# Identify all STR locus names from the columns ('<Locus>_a_p1' etc.)
cols = df.columns
locus_names = sorted({col[:-5] for col in cols if col.endswith('_a_p1')})
print(f"Detected {len(locus_names)} STR loci:")
for locus in locus_names:
    print(" -", locus)


# %% ===== CELL 8 =====



# %% ===== CELL 9 =====
# Duplicate STR Profile Detection

# Identify Profile Columns
# These are columns ending with "_p1" (Person 1) and "_p2" (Person 2)
p1_cols = [col for col in df.columns if col.endswith('_p1')]
p2_cols = [col for col in df.columns if col.endswith('_p2')]

# Convert Each Profile to a Unique String Signature
# Join all STR alleles into a single string for comparison
p1_profiles = df[p1_cols].astype(str).agg('-'.join, axis=1)
p2_profiles = df[p2_cols].astype(str).agg('-'.join, axis=1)

# Combine Both Profiles into One List
all_profiles = pd.concat([p1_profiles, p2_profiles], ignore_index=True)

#  Check for Duplicates Across All Profiles
duplicate_mask = all_profiles.duplicated(keep=False)  # Flag all repeated
duplicates_df = all_profiles[duplicate_mask]

# Output the Results
print(" Total individual STR profiles in dataset:", len(all_profiles))
print(" Repeated STR profiles found:", duplicate_mask.sum())
print(" Unique duplicated profiles:", duplicates_df.nunique())

#  View the duplicated profiles
if not duplicates_df.empty:
    print("\n Duplicated STR Profiles:")
    display(duplicates_df.value_counts())
else:
    print("\n No duplicate STR profiles found across all individuals.")



# %% ===== CELL 10 =====

# feature engineering
def compute_locus_features(a1, a2, b1, b2):
    """Compute per-locus features given two alleles for person1 (a1,a2) and person2 (b1,b2)."""
    features = {}
    # Check for missing data:
    if pd.isna(a1) or pd.isna(a2) or pd.isna(b1) or pd.isna(b2):
        # If any allele missing, we'll handle by skipping this locus in aggregation.
        return None

    # Ensure alleles are numeric (float or int) for comparisons and differences
    a1, a2, b1, b2 = float(a1), float(a2), float(b1), float(b2)

    # Compute shared alleles:
    # this is done by multiset intersection. the alleles are put  in lists (since sorted) and count matches.
    alleles_p1 = [a1, a2]
    alleles_p2 = [b1, b2]
    shared = 0
    # Use two pointers or simple comparisons since small list
    # Sort not strictly needed if data already sorted, but let's ensure:
    alleles_p1.sort()
    alleles_p2.sort()
    i = j = 0
    while i < 2 and j < 2:
        if alleles_p1[i] == alleles_p2[j]:
            shared += 1
            i += 1
            j += 1
        elif alleles_p1[i] < alleles_p2[j]:
            i += 1
        else:
            j += 1

    features['shared_count'] = shared
    # IBS flags
    features['ibs0'] = 1 if shared == 0 else 0
    features['ibs1'] = 1 if shared == 1 else 0
    features['ibs2'] = 1 if shared == 2 else 0

    # Opposing homozygote
    opp_hom = 0
    # Check if both homozygous and different allele values
    if a1 == a2 and b1 == b2 and a1 != b1:
        opp_hom = 1
    features['opp_homozygote'] = opp_hom

    # Differences for gap calculations
    diffs = []
    for x in alleles_p1:
        for y in alleles_p2:
            diffs.append(abs(x - y))
    min_gap = min(diffs)
    # Compute "mean best gap": average of best matches for each allele set
    # Best match for each allele in person1:
    best_p1_a1 = min(abs(a1 - b1), abs(a1 - b2))
    best_p1_a2 = min(abs(a2 - b1), abs(a2 - b2))
    best_p2_b1 = min(abs(b1 - a1), abs(b1 - a2))
    best_p2_b2 = min(abs(b2 - a1), abs(b2 - a2))
    # The average of best gaps (taking both person's perspective)
    mean_best_gap = (best_p1_a1 + best_p1_a2 + best_p2_b1 + best_p2_b2) / 4.0

    features['min_gap'] = min_gap
    features['mean_best_gap'] = mean_best_gap

    # Parent-child compatibility
    features['pc_compatible'] = 1 if shared >= 1 else 0

    return features

def extract_features(pair_row):
    """Extract aggregated features for one pair (one row of original DataFrame)."""
    agg = {
        'ibs0_count': 0,
        'ibs1_count': 0,
        'ibs2_count': 0,
        'opp_hom_count': 0,
        'min_gap_list': [],        # will gather min_gap for each locus
        'mean_best_gap_list': [], # will gather mean_best_gap for each locus
        'pc_compatible_count': 0,
        'missing_loci_count': 0,
        'total_loci': 0
    }
    # Iterate over each locus:
    for locus in locus_names:
        a1 = pair_row.get(f'{locus}_a_p1')
        a2 = pair_row.get(f'{locus}_b_p1')
        b1 = pair_row.get(f'{locus}_a_p2')
        b2 = pair_row.get(f'{locus}_b_p2')
        feats = compute_locus_features(a1, a2, b1, b2)
        if feats is None:
            agg['missing_loci_count'] += 1
            continue
        # If we got features, aggregate them
        agg['total_loci'] += 1
        agg['ibs0_count'] += feats['ibs0']
        agg['ibs1_count'] += feats['ibs1']
        agg['ibs2_count'] += feats['ibs2']
        agg['opp_hom_count'] += feats['opp_homozygote']
        agg['pc_compatible_count'] += feats['pc_compatible']
        agg['min_gap_list'].append(feats['min_gap'])
        agg['mean_best_gap_list'].append(feats['mean_best_gap'])
    # Now compute derived stats
    total = agg['total_loci']
    if total > 0:
        # Proportions (only if at least one locus with data)
        ibs0_prop = agg['ibs0_count'] / total
        ibs1_prop = agg['ibs1_count'] / total
        ibs2_prop = agg['ibs2_count'] / total
        opp_hom_prop = agg['opp_hom_count'] / total
        mean_min_gap = np.mean(agg['min_gap_list']) if agg['min_gap_list'] else np.nan
        std_min_gap  = np.std(agg['min_gap_list']) if agg['min_gap_list'] else np.nan
        mean_mbg = np.mean(agg['mean_best_gap_list']) if agg['mean_best_gap_list'] else np.nan
        std_mbg  = np.std(agg['mean_best_gap_list']) if agg['mean_best_gap_list'] else np.nan
    else:
        # If no locus data at all (should not happen often), set defaults
        ibs0_prop = ibs1_prop = ibs2_prop = opp_hom_prop = 0.0
        mean_min_gap = std_min_gap = np.nan
        mean_mbg = std_mbg = np.nan

    features = {
        # Counts
        'count_ibs0': agg['ibs0_count'],
        'count_ibs1': agg['ibs1_count'],
        'count_ibs2': agg['ibs2_count'],
        'count_opp_homozygotes': agg['opp_hom_count'],
        'count_pc_compatible': agg['pc_compatible_count'],
        'pc_inconsistent_loci': agg['ibs0_count'],  # same as count of ibs0
        'total_loci': total,
        'missing_loci': agg['missing_loci_count'],
        # Proportions
        'prop_ibs0': ibs0_prop,
        'prop_ibs1': ibs1_prop,
        'prop_ibs2': ibs2_prop,
        'prop_opp_homozygotes': opp_hom_prop,
        # Gaps statistics
        'mean_min_gap': mean_min_gap,
        'std_min_gap': std_min_gap,
        'mean_best_gap': mean_mbg,
        'std_best_gap': std_mbg
    }
    return features


# %% ===== CELL 11 =====
# Apply feature extraction to all pairs
features_df = df.apply(lambda row: pd.Series(extract_features(row)), axis=1)
# Add the relationship_type label back to the features DataFrame
features_df['relationship_type'] = df['relationship_type']

print("Feature engineering complete. Sample of engineered features:")
display(features_df.tail(5))
print("\nFeature columns:", list(features_df.columns))


# %% ===== CELL 12 =====
# GroupKFold with Family-Based Grouping + Hyperparameter Tuning

# Step 1: Create group labels based on family IDs
def get_family_id(person_id):
    if pd.isna(person_id):
        return None
    return str(person_id).split('_')[0]

p1_family = df['p1_id'].apply(get_family_id)
p2_family = df['p2_id'].apply(get_family_id)

pair_groups = []
for fam1, fam2 in zip(p1_family, p2_family):
    if fam1 == fam2:
        group = fam1
    else:
        fams = sorted([str(fam1), str(fam2)])
        group = f"{fams[0]}_{fams[1]}"
    pair_groups.append(group)

pair_groups = np.array(pair_groups)
print("Group labels created. Example:", pair_groups[:10])

# Step 2: Prepare features and labels
label_encoder = LabelEncoder()
y = label_encoder.fit_transform(features_df['relationship_type'])

X = features_df.drop(['relationship_type'], axis=1)
X = X.fillna(X.mean())

# Step 3: Standardize features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)



# %% ===== CELL 13 =====
# --- 1) GROUP-AWARE TRAIN/TEST SPLIT ---
gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
train_idx, test_idx = next(gss.split(X, y, groups=pair_groups))

X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
y_train, y_test = y[train_idx], y[test_idx]
group_train, group_test = pair_groups[train_idx], pair_groups[test_idx]

# --- 2) LEAK-FREE PIPELINE (SCALER INSIDE CV) ---
pipe = Pipeline([
    ('scaler', StandardScaler()),
    ('clf', SVC(decision_function_shape='ovr', probability=True)) # Enable probability for confidence curves
])

# --- 3) SAFE N_SPLITS ---
n_unique_groups = np.unique(group_train).size
n_splits = min(10, max(2, n_unique_groups))
# Use StratifiedGroupKFold
from sklearn.model_selection import StratifiedGroupKFold
# Note: StratifiedGroupKFold's split method requires X and y, but groups are used for splitting.
# We pass X_train and y_train here for the splitting on the training data.
sgkf_train = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=42)


# --- 4) GRID (OPTIONALLY INCLUDE CLASS WEIGHT) ---
param_grid_svm = {
    'clf__C': [0.1, 1, 10],
    'clf__gamma': ['scale', 'auto'],
    'clf__kernel': ['rbf', 'linear'],
    # 'clf__class_weight': [None, 'balanced']  # uncomment if imbalance is an issue
}

grid_search_svm = GridSearchCV(
    estimator=pipe,
    param_grid=param_grid_svm,
    cv=sgkf_train.split(X_train, y_train, groups=group_train), # Use sgkf_train.split() with training data and groups
    scoring='f1_weighted',
    n_jobs=-1,
    verbose=1,
    refit=True,
    return_train_score=True
)

grid_search_svm.fit(X_train, y_train, groups=group_train) # Pass groups to fit for GroupKFold compatibility


print("Best params:", grid_search_svm.best_params_)
print("Best CV F1_weighted:", grid_search_svm.best_score_)


# --- 5) TEST EVAL ---
# X_test needs to be scaled using the scaler fitted on the TRAINING data
# The pipeline handles this automatically when calling predict
y_pred_test = grid_search_svm.predict(X_test)

accuracy = accuracy_score(y_test, y_pred_test)
f1 = f1_score(y_test, y_pred_test, average='weighted')
recall = recall_score(y_test, y_pred_test, average='weighted')
precision = precision_score(y_test, y_pred_test, average='weighted')

print("Test Accuracy:", accuracy)
print("Test F1:", f1)
print("Test Recall:", recall)
print("Test Precision:", precision)
print("\nClassification Report:\n",
      classification_report(y_test, y_pred_test, target_names=label_encoder.classes_))

# --- 6) ROC (use estimator's class order to binarize) ---
best_clf = grid_search_svm.best_estimator_.named_steps['clf']
class_order = best_clf.classes_  # robust class order


y_test_bin = label_binarize(y_test, classes=class_order)

# decision_function shape: (n_samples, n_classes)
# y_score = grid_search_svm.decision_function(X_test) # Not needed if using predict_proba

# For multi-class ROC AUC, use probabilities if available, otherwise decision_function
try:
    y_prob = grid_search_svm.predict_proba(X_test)
    # Use y_test_bin and y_prob for roc_auc_score
    roc_auc = roc_auc_score(y_test_bin, y_prob, average='macro')
    print("ROC AUC (macro):", roc_auc)
except AttributeError:
    print("Model does not support predict_proba for ROC AUC calculation.")
    # If predict_proba is not available, ROC AUC cannot be calculated reliably for multi-class

# --- 7) PLOT ROC (sky-blue background) ---
if 'y_prob' in locals(): # Only plot if y_prob was successfully calculated
    plt.figure(figsize=(6, 4)) # Remove facecolor
    ax = plt.gca()
    # ax.set_facecolor('#E3F2FD') # Remove background color

    colors = ['#1f77b4', '#ffbf00', '#2ca02c', '#d62728', '#9467bd']
    for i, cls in enumerate(class_order):
        # Use y_test_bin and y_prob[:, i] for roc_curve
        fpr, tpr, _ = roc_curve(y_test_bin[:, i], y_prob[:, i])
        roc_auc_i = auc(fpr, tpr)
        plt.plot(fpr, tpr, color=colors[i % len(colors)],
                 label=f"{label_encoder.inverse_transform([cls])[0]} (AUC={roc_auc_i:.2f})", linewidth=2)

    plt.plot([0, 1], [0, 1], 'k--', label='Random')
    plt.title("ROC Curves – Test Set", fontsize=14, fontweight='bold')
    plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
    plt.legend(loc="lower right", frameon=True, facecolor='white', edgecolor='gray')
    # plt.grid(True, color='white', linewidth=0.6) # Remove grid
    plt.tight_layout(); plt.show()

# --- 8) CONFUSION MATRIX ---
conf_matrix = confusion_matrix(y_test, y_pred_test, labels=class_order)
plt.figure(figsize=(6, 4))
sns.heatmap(conf_matrix, annot=True, fmt='d',
            cmap=sns.color_palette(["#1f77b4", "#ffbf00"], as_cmap=True),
            xticklabels=label_encoder.inverse_transform(class_order),
            yticklabels=label_encoder.inverse_transform(class_order))
plt.title("Confusion Matrix – Test Set")
plt.xlabel("Predicted"); plt.ylabel("Actual")
plt.tight_layout(); plt.show()

# --- 9) Precision-Recall Curve (Macro Average) ---
# Check if predict_proba is available before attempting PR curves
if 'y_prob' in locals():
    plt.figure(figsize=(6, 4))
    ax = plt.gca()


    # For macro averaging, calculate PR for each class and average
    precision_vals = dict() # Use different variable names to avoid conflict
    recall_vals = dict() # Use different variable names
    average_precision = dict()
    for i, cls in enumerate(class_order):
        # Use y_test_bin and y_prob[:, i] for precision_recall_curve
        precision_vals[i], recall_vals[i], _ = precision_recall_curve(y_test_bin[:, i], y_prob[:, i])
        average_precision[i] = auc(recall_vals[i], precision_vals[i])
        plt.plot(recall_vals[i], precision_vals[i], color=colors[i % len(colors)],
                 label=f"{label_encoder.inverse_transform([cls])[0]} (AP={average_precision[i]:.2f})", linewidth=2)

    # Micro-average Precision-Recall curve
    precision_vals["micro"], recall_vals["micro"], _ = precision_recall_curve(y_test_bin.ravel(), y_prob.ravel())
    pr_auc_micro_svc = auc(recall_vals["micro"], precision_vals["micro"]) # Calculate micro PR AUC for SVC
    plt.plot(recall_vals["micro"], precision_vals["micro"], color='deeppink', linestyle=':', linewidth=4,
             label=f'Micro-average (AP={pr_auc_micro_svc:.2f})') # Use the calculated micro PR AUC


    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title('Precision-Recall Curve – Test Set (Macro Average)', fontsize=14, fontweight='bold')
    plt.legend(loc="lower left", frameon=True, facecolor='white', edgecolor='gray')
    # plt.grid(True, color='white', linewidth=0.6) # Remove grid
    plt.tight_layout(); plt.show()

# --- 10) Confidence Curves (Precision, Recall, F1 vs. Confidence Threshold) ---
# Check if predict_proba is available before attempting Confidence curves
if 'y_prob' in locals():
    # Calculate confidence for the predicted class
    y_confidences = np.max(y_prob, axis=1)
    # Get the predicted class label indices
    y_pred_indices = np.argmax(y_prob, axis=1)

    # Create a DataFrame to easily sort and group by confidence
    confidence_df = pd.DataFrame({
        'confidence': y_confidences,
        'actual': y_test,
        'predicted': y_pred_indices
    })

    # Sort by confidence
    confidence_df = confidence_df.sort_values('confidence')

    # Calculate cumulative metrics at different confidence thresholds
    thresholds = np.linspace(0, 1, 100) # Use 100 thresholds between 0 and 1
    precision_at_threshold = []
    recall_at_threshold = []
    f1_at_threshold = []
    valid_thresholds = []

    for threshold in thresholds:
        # Filter predictions where confidence is >= threshold
        subset_df = confidence_df[confidence_df['confidence'] >= threshold]

        if len(subset_df) > 0:
            valid_thresholds.append(threshold)
            actual_subset = subset_df['actual']
            predicted_subset = subset_df['predicted']

            # Calculate metrics (handle cases where a class might not be present in the subset)
            # Use zero_division=0 to avoid warnings and get 0 score if no samples for a class
            precision_at_threshold.append(precision_score(actual_subset, predicted_subset, average='weighted', zero_division=0))
            recall_at_threshold.append(recall_score(actual_subset, predicted_subset, average='weighted', zero_division=0))
            f1_at_threshold.append(f1_score(actual_subset, predicted_subset, average='weighted', zero_division=0))
        else:
             # If no samples meet the threshold, metrics are undefined or 0 depending on interpretation
             # Here we just skip, the plot will only go up to the highest confidence where samples exist
             pass


    # Plotting Confidence Curves
    plt.figure(figsize=(6, 4))
    ax = plt.gca()


    plt.plot(valid_thresholds, precision_at_threshold, label='Precision', color='#1f77b4', linewidth=2)
    plt.plot(valid_thresholds, recall_at_threshold, label='Recall', color='#ffbf00', linewidth=2)
    plt.plot(valid_thresholds, f1_at_threshold, label='F1 Score', color='#2ca02c', linewidth=2)

    plt.xlabel("Confidence Threshold")
    plt.ylabel("Score (Weighted Average)")
    plt.title("Performance vs. Confidence Threshold – Test Set", fontsize=14, fontweight='bold')
    plt.legend(frameon=True, facecolor='white', edgecolor='gray')
    plt.ylim(-0.05, 1.05) # Ensure y-axis is between 0 and 1 (with a little padding)
    plt.tight_layout(); plt.show()


# %% ===== CELL 14 =====
#  XGBoost with GroupKFold + GridSearchCV + Full Evaluation

# X_train, X_test, y_train, y_test, group_train, group_test were already created
# in the previous cell using GroupShuffleSplit.

# Step 5: Define hyperparameter grid
param_grid_xgb = {
    'clf__n_estimators': [100, 200, 300],
    'clf__max_depth': [3, 5, 7],
    'clf__learning_rate': [0.01, 0.05, 0.1],
    'clf__subsample': [0.8, 1.0],
    'clf__colsample_bytree': [0.8, 1.0]
}

# Step 6: Initialize model and GridSearchCV
# Put StandardScaler inside the pipeline for leak-free cross-validation
pipe_xgb = Pipeline([
    ('scaler', StandardScaler()),
    ('clf', XGBClassifier(objective='multi:softmax',
                          num_class=len(np.unique(y)), # Use total number of unique classes in y
                          random_state=42,
                          use_label_encoder=False,
                          eval_metric='mlogloss'))
])


# Use GroupKFold on the training groups
n_unique_groups_train = np.unique(group_train).size
n_splits_xgb = min(10, max(2, n_unique_groups_train))
gkf_train_xgb = GroupKFold(n_splits=n_splits_xgb)


grid_search_xgb = GridSearchCV(
    estimator=pipe_xgb,
    param_grid=param_grid_xgb,
    cv=gkf_train_xgb.split(X_train, y_train, groups=group_train), # Cross-validate on training data
    scoring='f1_weighted',
    verbose=1,
    n_jobs=-1,
    refit=True # Refit on the entire training data after finding best params
)

# Step 7: Fit model on the training data only
grid_search_xgb.fit(X_train, y_train)


# Step 8: Results from Grid Search
print("Best Parameters (XGBoost):", grid_search_xgb.best_params_)
print("Best CV F1 Score (XGBoost):", grid_search_xgb.best_score_)


# Step 9: Final evaluation on the held-out test set
y_pred_test_xgb = grid_search_xgb.predict(X_test)

print("\nFinal Classification Report (XGBoost - Test Set):")
print(classification_report(y_test, y_pred_test_xgb, target_names=label_encoder.classes_))

# Accuracy, F1, Recall on Test Set
acc_test_xgb = accuracy_score(y_test, y_pred_test_xgb)
f1_test_xgb = f1_score(y_test, y_pred_test_xgb, average='weighted')
recall_test_xgb = recall_score(y_test, y_pred_test_xgb, average='weighted')
precision_test_xgb = precision_score(y_test, y_pred_test_xgb, average='weighted')


print(f" Test Accuracy: {acc_test_xgb:.4f}")
print(f" Test F1 Score (weighted): {f1_test_xgb:.4f}")
print(f" Test Recall (weighted): {recall_test_xgb:.4f}")
print(f" Test Precision (weighted): {precision_test_xgb:.4f}")


# Plotting on Test Se

# Confusion Matrix
conf_matrix_xgb = confusion_matrix(y_test, y_pred_test_xgb, labels=grid_search_xgb.best_estimator_.named_steps['clf'].classes_)
plt.figure(figsize=(6, 5))
sns.heatmap(conf_matrix_xgb, annot=True, fmt='d',
            cmap=sns.color_palette(["#1f77b4", "#ffbf00"], as_cmap=True),
            xticklabels=label_encoder.inverse_transform(grid_search_xgb.best_estimator_.named_steps['clf'].classes_),
            yticklabels=label_encoder.inverse_transform(grid_search_xgb.best_estimator_.named_steps['clf'].classes_))
plt.title("XGBoost - Confusion Matrix – Test Set")
plt.xlabel("Predicted"); plt.ylabel("Actual")
plt.tight_layout(); plt.show()


# ROC and PR Curve (if model supports predict_proba)
if hasattr(grid_search_xgb.best_estimator_, "predict_proba"):
    # Need probabilities on the test set
    y_prob_test_xgb = grid_search_xgb.predict_proba(X_test)

    # Use the class order from the fitted estimator
    class_order_xgb = grid_search_xgb.best_estimator_.named_steps['clf'].classes_
    y_test_bin_xgb = label_binarize(y_test, classes=class_order_xgb)

    # ROC-AUC (Macro)
    roc_auc_macro_xgb = roc_auc_score(y_test_bin_xgb, y_prob_test_xgb, average='macro')
    print(f"\n ROC-AUC Score (Macro - Test Set): {roc_auc_macro_xgb:.4f}")

    plt.figure(figsize=(6, 4))
    colors = ['#1f77b4', '#ffbf00', '#2ca02c', '#d62728', '#9467bd']
    for i, cls in enumerate(class_order_xgb):
        fpr, tpr, _ = roc_curve(y_test_bin_xgb[:, i], y_prob_test_xgb[:, i])
        roc_auc_i = auc(fpr, tpr)
        plt.plot(fpr, tpr, color=colors[i % len(colors)],
                 label=f"{label_encoder.inverse_transform([cls])[0]} (AUC={roc_auc_i:.2f})", linewidth=2)

    plt.plot([0, 1], [0, 1], 'k--', label='Random')
    plt.title("XGBoost - ROC Curves – Test Set", fontsize=14, fontweight='bold')
    plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
    plt.legend(loc="lower right", frameon=True, facecolor='white', edgecolor='gray', fontsize=6)
    plt.tight_layout(); plt.show()


    # PR-AUC
    precision_vals_xgb, recall_vals_xgb, _ = precision_recall_curve(y_test_bin_xgb.ravel(), y_prob_test_xgb.ravel())
    pr_auc_xgb = auc(recall_vals_xgb, precision_vals_xgb)
    print(f" PR-AUC Score (Test Set): {pr_auc_xgb:.4f}")

    plt.figure(figsize=(6, 4))
    # For macro averaging, calculate PR for each class and average
    precision_per_class = dict()
    recall_per_class = dict()
    average_precision_per_class = dict()
    for i, cls in enumerate(class_order_xgb):
        precision_per_class[i], recall_per_class[i], _ = precision_recall_curve(y_test_bin_xgb[:, i], y_prob_test_xgb[:, i])
        average_precision_per_class[i] = auc(recall_per_class[i], precision_per_class[i])
        plt.plot(recall_per_class[i], precision_per_class[i], color=colors[i % len(colors)],
                 label=f"{label_encoder.inverse_transform([cls])[0]} (AP={average_precision_per_class[i]:.2f})", linewidth=2)

    # Micro-average Precision-Recall curve
    precision_per_class["micro"], recall_per_class["micro"], _ = precision_recall_curve(y_test_bin_xgb.ravel(), y_prob_test_xgb.ravel())
    average_precision_per_class["micro"] = auc(recall_per_class["micro"], precision_per_class["micro"])
    plt.plot(recall_per_class["micro"], precision_per_class["micro"], color='deeppink', linestyle=':', linewidth=4,
             label=f'Micro-average (AP={average_precision_per_class["micro"]:.2f})')


    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title("XGBoost - Precision-Recall Curve – (Macro Average)")
    plt.legend(loc="lower left", frameon=True, facecolor='white', edgecolor='gray', fontsize=6)
    plt.tight_layout(); plt.show()


    # Confidence Curves (Precision, Recall, F1 vs. Confidence Threshold)
    # Calculate confidence for the predicted class on the test set
    y_confidences_test = np.max(y_prob_test_xgb, axis=1)
    # Get the predicted class label indices on the test set
    y_pred_indices_test = np.argmax(y_prob_test_xgb, axis=1)

    # Create a DataFrame to easily sort and group by confidence
    confidence_df_test = pd.DataFrame({
        'confidence': y_confidences_test,
        'actual': y_test,  # Use the test set y here
        'predicted': y_pred_indices_test
    })

    # Sort by confidence
    confidence_df_test = confidence_df_test.sort_values('confidence')

    # Calculate cumulative metrics at different confidence thresholds
    thresholds = np.linspace(0, 1, 100) # Use 100 thresholds between 0 and 1
    precision_at_threshold = []
    recall_at_threshold = []
    f1_at_threshold = []
    valid_thresholds = []

    for threshold in thresholds:
        # Filter predictions where confidence is >= threshold
        subset_df = confidence_df_test[confidence_df_test['confidence'] >= threshold]

        if len(subset_df) > 0:
            valid_thresholds.append(threshold)
            actual_subset = subset_df['actual']
            predicted_subset = subset_df['predicted']

            # Calculate metrics (handle cases where a class might not be present in the subset)
            # Use zero_division=0 to avoid warnings and get 0 score if no samples for a class
            precision_at_threshold.append(precision_score(actual_subset, predicted_subset, average='weighted', zero_division=0))
            recall_at_threshold.append(recall_score(actual_subset, predicted_subset, average='weighted', zero_division=0))
            f1_at_threshold.append(f1_score(actual_subset, predicted_subset, average='weighted', zero_division=0))
        else:
             # If no samples meet the threshold, metrics are undefined or 0 depending on interpretation
             # Here we just skip, the plot will only go up to the highest confidence where samples exist
             pass

    # Plotting Confidence Curves
    plt.figure(figsize=(6, 4))
    plt.plot(valid_thresholds, precision_at_threshold, label='Precision', color='#1f77b4', linewidth=2)
    plt.plot(valid_thresholds, recall_at_threshold, label='Recall', color='#ffbf00', linewidth=2)
    plt.plot(valid_thresholds, f1_at_threshold, label='F1 Score', color='#2ca02c', linewidth=2)

    plt.xlabel("Confidence Threshold")
    plt.ylabel("Score (Weighted Average)")
    plt.title("XGBoost - Performance vs. Confidence Threshold – Test Set", fontsize=14, fontweight='bold')
    plt.legend(frameon=True, facecolor='white', edgecolor='gray', fontsize=6)
    plt.ylim(-0.05, 1.05) # Ensure y-axis is between 0 and 1 (with a little padding)
    plt.tight_layout(); plt.show()


else:
    print("⚠️ No predict_proba() available. ROC & PR-AUC and Confidence curves not computed.")


# %% ===== CELL 15 =====
'''
num_labels = len(unique_labels)

train_label_counts = train_df["label_id"].value_counts().sort_index()
class_counts = train_label_counts.values
class_weights = 1.0 / class_counts
class_weights = class_weights / class_weights.sum() * num_labels  # normalised
class_weights_tensor = torch.tensor(class_weights, dtype=torch.float)
display(class_weights_tensor)

'''


# %% ===== CELL 16 =====
import pandas as pd
import numpy as np

# ==========================================
# Summary table for all models (CV + Test)
# ==========================================

summary_rows = [
    {
        "Model": "SVM",
        "CV_F1_weighted": grid_search_svm.best_score_,
        "Accuracy_test": accuracy,
        "F1_weighted_test": f1,
        "Recall_weighted_test": recall,
        "Precision_weighted_test": precision,
        "ROC_AUC_macro_test": roc_auc,                # from SVM block
        "PR_AUC_micro_test": pr_auc_micro_svc         # from SVM PR curve block
    },
    {
        "Model": "XGBoost",
        "CV_F1_weighted": grid_search_xgb.best_score_,
        "Accuracy_test": acc_test_xgb,
        "F1_weighted_test": f1_test_xgb,
        "Recall_weighted_test": recall_test_xgb,
        "Precision_weighted_test": precision_test_xgb,
        "ROC_AUC_macro_test": roc_auc_macro_xgb,
        "PR_AUC_micro_test": pr_auc_xgb
    },
]

summary_df = pd.DataFrame(summary_rows)

# Sort by test F1 (descending)
summary_df_sorted = summary_df.sort_values(by="F1_weighted_test", ascending=False).reset_index(drop=True)

print("==== Model Performance Summary (CV + Test) ====")
display(summary_df_sorted)

# Optional: pretty styling in notebooks
try:
    display(summary_df_sorted.style.background_gradient(cmap="Blues"))
except Exception:
    pass

# --------------------------------
# Pick the best model by Test F1_weighted
# --------------------------------
best_row = summary_df_sorted.iloc[0]
best_model_name = best_row["Model"]

print("\nBest model based on Test F1 (weighted):")
print(f" -> {best_model_name}")
print("\nMetrics for best model:")
print(best_row)



# %% ===== CELL 17 =====
# ===========================
# SHAP Explainability for Best Model
# (Force plot only when best model is XGBoost)
# ===========================

!pip install shap --quiet


import shap

shap.initjs()

# Make sure summary_df_sorted already exists from the previous summary code
best_model_name = summary_df_sorted.loc[0, "Model"]
print(f"Best model for SHAP analysis: {best_model_name}")

# --------------------------
# Helper: SHAP for tree models (used ONLY for XGBoost here)
# --------------------------
def shap_for_tree_pipeline(pipe, X_train, X_test, feature_names, model_label="Model"):
    """
    pipe: sklearn Pipeline with at least 'scaler' and 'clf'
    X_train, X_test: pandas DataFrame
    """
    clf = pipe.named_steps['clf']
    scaler = pipe.named_steps['scaler']

    # Scale features like in training
    X_train_scaled = pd.DataFrame(
        scaler.transform(X_train),
        columns=feature_names
    )
    X_test_scaled = pd.DataFrame(
        scaler.transform(X_test),
        columns=feature_names
    )

    # Background sample (optional but helps stabilise SHAP)
    background = X_train_scaled.sample(min(200, len(X_train_scaled)), random_state=42)

    print(f"\nFitting SHAP TreeExplainer for {model_label}...")
    explainer = shap.TreeExplainer(clf, data=background)

    # Sample of test data for SHAP plots
    X_test_sample = X_test_scaled.sample(min(200, len(X_test_scaled)), random_state=42)
    shap_values = explainer.shap_values(X_test_sample)

    # 1) Summary (beeswarm)
    print(f"\nSHAP Summary Plot for {model_label}:")
    shap.summary_plot(
        shap_values,
        X_test_sample,
        feature_names=feature_names,
        class_names=label_encoder.classes_
    )

    # 2) Bar plot of mean |SHAP|
    print(f"\nSHAP Feature Importance (bar) for {model_label}:")
    shap.summary_plot(
        shap_values,
        X_test_sample,
        feature_names=feature_names,
        plot_type="bar",
        class_names=label_encoder.classes_
    )

    # 3) Force plot for a single instance (for XGBoost best model)
    idx = 0              # explain first instance in X_test_sample
    class_to_explain = 0 # explain first class (adjust if needed)

    print(
        f"\nExplaining one test instance (index {idx}) for "
        f"{model_label} (Class {class_to_explain} - {label_encoder.classes_[class_to_explain]}):"
    )

    try:
        if isinstance(shap_values, list):
            # Multi-class: list of arrays [n_classes][n_samples, n_features]
            instance_shap = shap_values[class_to_explain][idx, :]
            base_value = explainer.expected_value[class_to_explain]
        else:
            # Binary/regressor: single array [n_samples, n_features]
            instance_shap = shap_values[idx, :]
            base_value = explainer.expected_value

        instance_data = X_test_sample.iloc[idx, :]

        shap.force_plot(
            base_value,
            instance_shap,
            instance_data,
            feature_names=feature_names
        )
    except IndexError as e:
        print(f"Warning: shap.force_plot encountered an IndexError: {e}")
        print("Please refer to the summary/bar plots for feature importance.")
    except Exception as e:
        print(f"Warning: An unexpected error occurred during shap.force_plot: {e}")
        print("Please refer to the summary/bar plots for feature importance.")

# --------------------------
# Helper: SHAP for hybrid LSTM–XGB (no force)
# --------------------------
def shap_for_lstm_xgb(pipe, X_train_emb, X_test_emb, model_label="LSTM–XGBoost"):
    clf = pipe.named_steps['clf']
    scaler = pipe.named_steps['scaler']

    emb_dim = X_train_emb.shape[1]
    feature_names = [f"emb_{i}" for i in range(emb_dim)]

    X_train_scaled = pd.DataFrame(
        scaler.transform(X_train_emb),
        columns=feature_names
    )
    X_test_scaled = pd.DataFrame(
        scaler.transform(X_test_emb),
        columns=feature_names
    )

    background = X_train_scaled.sample(min(200, len(X_train_scaled)), random_state=42)

    print(f"\nFitting SHAP TreeExplainer for {model_label} (on embeddings)...")
    explainer = shap.TreeExplainer(clf, data=background)

    X_test_sample = X_test_scaled.sample(min(200, len(X_test_scaled)), random_state=42)
    shap_values = explainer.shap_values(X_test_sample)

    print(f"\nSHAP Summary Plot for {model_label}:")
    shap.summary_plot(
        shap_values,
        X_test_sample,
        feature_names=feature_names,
        class_names=label_encoder.classes_
    )

    print(f"\nSHAP Feature Importance (bar) for {model_label}:")
    shap.summary_plot(
        shap_values,
        X_test_sample,
        feature_names=feature_names,
        plot_type="bar",
        class_names=label_encoder.classes_
    )

# --------------------------
# Helper: generic SHAP (Kernel) for non-tree models (no force)
# --------------------------
def shap_for_generic_model(model, X_train, X_test, feature_names, model_label="Model"):
    background = X_train.sample(min(50, len(X_train)), random_state=42)
    X_test_sample = X_test.sample(min(50, len(X_test)), random_state=42)

    print(f"\nFitting SHAP KernelExplainer for {model_label} (this may take a while)...")

    def model_proba(data):
        return model.predict_proba(data)

    explainer = shap.KernelExplainer(model_proba, background.values)
    shap_values = explainer.shap_values(X_test_sample.values)

    print(f"\nSHAP Summary Plot for {model_label}:")
    shap.summary_plot(
        shap_values,
        X_test_sample,
        feature_names=feature_names,
        class_names=label_encoder.classes_
    )

    print(f"\nSHAP Feature Importance (bar) for {model_label}:")
    shap.summary_plot(
        shap_values,
        X_test_sample,
        feature_names=feature_names,
        plot_type="bar",
        class_names=label_encoder.classes_
    )

# ===========================
# Route to proper explainer based on best_model_name
# ===========================

if best_model_name == "XGBoost":
    # Best model is XGBoost → summary + bar + force plot
    shap_for_tree_pipeline(
        pipe=grid_search_xgb.best_estimator_,
        X_train=X_train,
        X_test=X_test,
        feature_names=X.columns,
        model_label="XGBoost"
    )

elif best_model_name == "LightGBM":
    shap_for_generic_model(
        model=grid_search_lgb.best_estimator_,
        X_train=X_train,
        X_test=X_test,
        feature_names=X.columns,
        model_label="LightGBM"
    )

elif best_model_name == "LSTM–XGBoost":
    shap_for_lstm_xgb(
        pipe=grid_search_xgb_h.best_estimator_,
        X_train_emb=X_train_emb,
        X_test_emb=X_test_emb,
        model_label="LSTM–XGBoost Hybrid"
    )

elif best_model_name == "SVM":
    shap_for_generic_model(
        model=grid_search_svm.best_estimator_,
        X_train=X_train,
        X_test=X_test,
        feature_names=X.columns,
        model_label="SVM"
    )

elif best_model_name == "MLP":
    shap_for_generic_model(
        model=grid_search_mlp.best_estimator_,
        X_train=X_train,
        X_test=X_test,
        feature_names=X.columns,
        model_label="MLP"
    )

elif best_model_name == "TabNet":
    class TabNetWrapper:
        def __init__(self, tabnet_model):
            self.model = tabnet_model
        def predict_proba(self, data):
            return self.model.predict_proba(np.array(data))

    tabnet_wrapper = TabNetWrapper(tabnet_model)

    shap_for_generic_model(
        model=tabnet_wrapper,
        X_train=X_train,
        X_test=X_test,
        feature_names=X.columns,
        model_label="TabNet"
    )

else:
    print(f"Best model '{best_model_name}' is not directly supported by the tree/generic paths above.")



# %% ===== CELL 18 =====



# %% ===== CELL 19 =====
# ================================================
# SHAP for Best Model (XGBoost only) + Force Plot
# ================================================

!pip install shap --quiet

import numpy as np
import pandas as pd
import shap

shap.initjs()

# Assumes these objects already exist:
# summary_df_sorted, grid_search_xgb, X_train, X_test, X, label_encoder

best_model_name = summary_df_sorted.loc[0, "Model"]
print(f"Best model for SHAP analysis: {best_model_name}")

if best_model_name != "XGBoost":
    print("Best model is not XGBoost, skipping SHAP force plot.")
else:
    # -----------------------------
    # 1. Extract trained XGBoost pipeline
    # -----------------------------
    xgb_pipe = grid_search_xgb.best_estimator_
    clf    = xgb_pipe.named_steps["clf"]
    scaler = xgb_pipe.named_steps["scaler"]

    feature_names = X.columns

    # -----------------------------
    # 2. Scale data the same way as training
    # -----------------------------
    X_train_scaled = pd.DataFrame(
        scaler.transform(X_train),
        columns=feature_names
    )
    X_test_scaled = pd.DataFrame(
        scaler.transform(X_test),
        columns=feature_names
    )

    # Background sample for TreeExplainer
    background = X_train_scaled.sample(min(200, len(X_train_scaled)), random_state=42)

    # -----------------------------
    # 3. Build TreeExplainer and compute SHAP values
    # -----------------------------
    print("\nFitting SHAP TreeExplainer for XGBoost...")
    explainer = shap.TreeExplainer(clf, data=background)

    # Take a subset of test data for plotting
    X_test_sample = X_test_scaled.sample(min(200, len(X_test_scaled)), random_state=42)
    shap_values = explainer.shap_values(X_test_sample)

    # -----------------------------
    # 4. SHAP summary (beeswarm) and bar plots
    # -----------------------------
    print("\nSHAP Summary Plot for XGBoost:")
    shap.summary_plot(
        shap_values,
        X_test_sample,
        feature_names=feature_names,
        class_names=label_encoder.classes_
    )

    print("\nSHAP Feature Importance (bar) for XGBoost:")
    shap.summary_plot(
        shap_values,
        X_test_sample,
        feature_names=feature_names,
        plot_type="bar",
        class_names=label_encoder.classes_
    )

    # -----------------------------
    # 5. SHAP force plot for one instance (class 0)
    #    Using SHAP v0.20+ syntax exactly:
    #    shap.plots.force(explainer.expected_value[0], shap_values_class0[idx])
    # -----------------------------
    idx = 0              # instance index in X_test_sample
    class_to_explain = 0 # 'avuncular' in your case

    print(
        f"\nSHAP Force Plot for one test instance (index {idx}) "
        f"for XGBoost (Class {class_to_explain} - {label_encoder.classes_[class_to_explain]}):"
    )

    try:
        # TreeExplainer for multiclass usually returns a list of arrays
        if isinstance(shap_values, list):
            # shap_values[0] -> SHAP values for class 0: shape (n_samples, n_features)
            shap_values_class0 = shap_values[class_to_explain]
            base_value = explainer.expected_value[class_to_explain]
            instance_shap = shap_values_class0[idx]
        else:
            # Binary/regression case
            base_value = explainer.expected_value
            instance_shap = shap_values[idx]

        # v0.20+ recommended call:
        # shap.plots.force(base_value, shap_values_for_instance)
        shap.plots.force(base_value, instance_shap)

    except Exception as e:
        print(f"Warning: Could not render SHAP force plot. Error: {e}")



# %% ===== CELL 20 =====



# %% ===== CELL 21 =====



# %% ===== CELL 22 =====
# =========================================================
# GUI INPUT FORM (24 LOCI) + XGBoost PREDICTION + SHAP
# =========================================================

!pip install shap ipywidgets --quiet

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap
import ipywidgets as widgets
from IPython.display import display, clear_output

'''
shap.initjs() # its a sign that shows at the top of the display which indicate the SHAp
                is rendering properly.
'''

# =========================================================
# SAFETY CHECK
# =========================================================
required = ["locus_names", "compute_locus_features", "extract_features",
            "X", "label_encoder", "grid_search_xgb"]

missing = [x for x in required if x not in globals()]
if missing:
    raise RuntimeError(f"Missing: {missing}. Run your training cells first.\nMissing: {missing}")


# =========================================================
# HELPER: CONVERT TEXT TO FLOAT / NaN
# =========================================================
def convert_allele(v):
    """
    Convert allele input string to float or NaN.
    Accepts e.g. '12', '13.2'. Blank -> NaN.
    """
    v = str(v).strip()
    if v == "":
        return np.nan
    try:
        return float(v)
    except Exception:
        return np.nan


# =========================================================
# BUILD WIDGET GRID FOR LOCI
# =========================================================
widgets_dict = {}

rows = []

# Header row: column names for the 4 allele boxes
header = widgets.HBox([
    widgets.Label("Locus", layout=widgets.Layout(width='100px')),
    widgets.Label("Person 1 A", layout=widgets.Layout(width='100px')),
    widgets.Label("Person 1 B", layout=widgets.Layout(width='100px')),
    widgets.Label("Person 2 A", layout=widgets.Layout(width='100px')),
    widgets.Label("Person 2 B", layout=widgets.Layout(width='100px')),
])
rows.append(header)

# One row per locus
for locus in locus_names:
    p1a = widgets.Text(placeholder='e.g. 12', layout=widgets.Layout(width='100px'))
    p1b = widgets.Text(placeholder='e.g. 14', layout=widgets.Layout(width='100px'))
    p2a = widgets.Text(placeholder='e.g. 11', layout=widgets.Layout(width='100px'))
    p2b = widgets.Text(placeholder='e.g. 13', layout=widgets.Layout(width='100px'))

    widgets_dict[locus] = (p1a, p1b, p2a, p2b)

    row = widgets.HBox([
        widgets.Label(f"{locus}", layout=widgets.Layout(width='100px')),
        p1a, p1b, p2a, p2b
    ])
    rows.append(row)

allele_form = widgets.VBox(rows)


# =========================================================
# RELATIONSHIP INPUT & BUTTON
# =========================================================
relationship_input = widgets.Text(
    description="Alleged:",
    placeholder=f"One of: {', '.join(label_encoder.classes_)}",
    layout=widgets.Layout(width='600px')
)

run_button = widgets.Button(
    description="Predict Relationship",
    button_style='success',
    layout=widgets.Layout(width='250px')
)

output_area = widgets.Output()


# =========================================================
# COLLECT ALLELES FROM WIDGETS
# =========================================================
def collect_alleles_from_widgets():
    """
    Read all allele text widgets and turn into a dict matching
    your original df structure:
       '<locus>_a_p1', '<locus>_b_p1', '<locus>_a_p2', '<locus>_b_p2'
    """
    row = {}
    for locus, (p1a, p1b, p2a, p2b) in widgets_dict.items():
        row[f"{locus}_a_p1"] = convert_allele(p1a.value)
        row[f"{locus}_b_p1"] = convert_allele(p1b.value)
        row[f"{locus}_a_p2"] = convert_allele(p2a.value)
        row[f"{locus}_b_p2"] = convert_allele(p2b.value)
    return row


# =========================================================
# SHAP EXPLAINABILITY (ROBUST SHAPE HANDLING)
# =========================================================
def explain_with_shap(xgb_pipe, X_new, pred_class_idx, feature_names, top_k=15):
    """
    Compute SHAP values for this single sample and plot a bar chart
    of the top |SHAP| contributors for the predicted class.

    Handles common shapes:
      - (1, n_features)
      - (1, n_classes, n_features)
      - (1, n_features, n_classes)
    """
    n_features = len(feature_names)
    n_classes = len(label_encoder.classes_)

    # Split pipeline
    scaler = xgb_pipe.named_steps['scaler']
    clf = xgb_pipe.named_steps['clf']

    # Scale current sample and background
    X_scaled = scaler.transform(X_new)  # (1, n_features)
    X_bg_scaled = scaler.transform(
        X.sample(min(200, len(X)), random_state=42)
    )

    explainer = shap.Explainer(clf, X_bg_scaled)
    shap_exp = explainer(X_scaled)
    vals = np.array(shap_exp.values)

    shap_vec = None

    if vals.ndim == 1:
        # (n_features,)
        shap_vec = vals

    elif vals.ndim == 2:
        # (1, n_features) or (n_features, 1)
        if vals.shape[1] == n_features:
            shap_vec = vals[0, :]
        elif vals.shape[0] == n_features:
            shap_vec = vals[:, 0]
        else:
            print(f"Unexpected 2D SHAP shape {vals.shape} for n_features={n_features}")
            return

    elif vals.ndim == 3:
        # (1, A, B) where A/B are (n_classes, n_features) or (n_features, n_classes)
        _, A, B = vals.shape

        if A == n_classes and B == n_features:
            # (1, n_classes, n_features)
            shap_vec = vals[0, pred_class_idx, :]
        elif A == n_features and B == n_classes:
            # (1, n_features, n_classes)
            shap_vec = vals[0, :, pred_class_idx]
        elif B == n_features:
            # assume last axis is features
            shap_vec = vals[0, 0, :]
        elif A == n_features:
            shap_vec = vals[0, :, 0]
        else:
            print(f"Unexpected 3D SHAP shape {vals.shape} for n_features={n_features}, n_classes={n_classes}")
            return
    else:
        print(f"Unsupported SHAP ndim={vals.ndim}, shape={vals.shape}")
        return

    shap_vec = np.array(shap_vec).flatten()
    if shap_vec.shape[0] != n_features:
        print(f"❌ SHAP vector length {len(shap_vec)} != n_features {n_features}.")
        print(f"Raw SHAP shape was {vals.shape}. Not plotting to avoid nonsense.")
        return

    # Build Series
    shap_series = pd.Series(shap_vec, index=feature_names)

    # Sort by absolute impact
    shap_sorted = shap_series.reindex(
        shap_series.abs().sort_values(ascending=False).index
    )
    shap_top = shap_sorted.head(top_k)

    print("\n========================================")
    print("        SHAP EXPLANATION (TOP FEATURES)")
    print("========================================")
    print("Feature                     SHAP value (sign = direction, magnitude = impact)")
    for feat, val in shap_top.items():
        print(f"{feat:28s}: {val:+.5f}")

    # Bar plot
    plt.figure(figsize=(8, max(4, 0.45 * len(shap_top))))
    y_pos = np.arange(len(shap_top))
    plt.barh(y_pos, shap_top.values)
    plt.yticks(y_pos, shap_top.index)
    plt.gca().invert_yaxis()
    plt.xlabel("SHAP value (for predicted class)")
    plt.title("Top feature contributions for this prediction (XGBoost)")
    plt.tight_layout()
    plt.show()


# =========================================================
# BUTTON CALLBACK
# =========================================================
def on_run_clicked(b):
    with output_area:
        clear_output()

        # 1) Collect alleles from the widget grid
        row_dict = collect_alleles_from_widgets()

        # 2) Feature engineering (same as training)
        pair_series = pd.Series(row_dict)
        feats = extract_features(pair_series)
        feat_df = pd.DataFrame([feats])

        # 3) Align features with training X
        X_new = feat_df.reindex(columns=X.columns, fill_value=0.0)

        # 4) Predict with best XGBoost pipeline
        pipe = grid_search_xgb.best_estimator_
        y_pred_idx = pipe.predict(X_new)[0]
        pred_label = label_encoder.inverse_transform([y_pred_idx])[0]
        y_proba = pipe.predict_proba(X_new)[0]

        # 5) Compare to alleged relationship
        print("=== PREDICTION RESULT (XGBoost) ===\n")
        print(f"Predicted relationship: {pred_label}\n")

        print("Class probabilities:")
        for i, cls in enumerate(label_encoder.classes_):
            print(f"  {cls:25s}: {y_proba[i]:.4f}")

        alleged_raw = relationship_input.value.strip()
        alleged_clean = alleged_raw.lower()
        mapped = None
        for cls in label_encoder.classes_:
            if cls.lower() == alleged_clean:
                mapped = cls
                break

        if mapped is None and alleged_raw != "":
            print("\n⚠ Alleged relationship not recognized among model classes.")
            print("  Known classes:", ", ".join(label_encoder.classes_))
        elif mapped is None and alleged_raw == "":
            print("\n(No alleged relationship provided.)")
        else:
            if mapped == pred_label:
                print(f"\n✅ AGREEMENT: alleged '{alleged_raw}' matches prediction '{pred_label}'.")
            else:
                print(f"\n❌ DISAGREEMENT:")
                print(f"   Alleged:   '{alleged_raw}' (mapped to '{mapped}')")
                print(f"   Predicted: '{pred_label}'")

        # 6) SHAP explanation for this single case
        print("\n--- SHAP Explanation (per engineered feature) ---")
        explain_with_shap(pipe, X_new, int(y_pred_idx), list(X.columns), top_k=15)


run_button.on_click(on_run_clicked)


# =========================================================
# DISPLAY THE ENTIRE UI
# =========================================================
print("ENTER ALLELES FOR ALL LOCI BELOW")
print("Each row is one locus; columns are Person 1 (A,B) and Person 2 (A,B).")
print("Leave blank for missing alleles.\n")

display(allele_form)
display(relationship_input)
display(run_button)
display(output_area)



# %% ===== CELL 23 =====
# =========================================================
# INTERACTIVE COMPARISON: ML PREDICTION vs LR METHOD
# =========================================================

import pandas as pd
import numpy as np
import ipywidgets as widgets
from IPython.display import display, clear_output

# ---------------------------------------------------------
# 1. Load allele frequency table and build lookup
# ---------------------------------------------------------
ALLELE_FREQ_FILE = '/content/drive/MyDrive/STR/Population_frequency.csv'

allele_freq_df = pd.read_csv(ALLELE_FREQ_FILE)

# Clean up locus and allele columns
allele_freq_df['Locus'] = allele_freq_df['Loci'].astype(str).str.strip()
allele_freq_df['Allele_str'] = allele_freq_df['Allele'].astype(str).str.strip()
allele_freq_df['Allele_num'] = pd.to_numeric(allele_freq_df['Allele'], errors='coerce')

# Fast exact string lookup dictionary
freq_dict = {
    (row['Locus'], row['Allele_str']): float(row['Frequency'])
    for _, row in allele_freq_df.iterrows()
}

def get_freq(locus, allele_str):
    """
    Look up allele frequency for (locus, allele_str).

    1. Try exact string match (e.g. '15' vs '15.3').
    2. If not found, try exact numeric match:
       - converts allele_str to float
       - matches against Allele_num WITHOUT rounding
         (so 15 != 15.3, but 15 == 15.0).
    Returns frequency or None if not found.
    """
    if allele_str is None:
        return None

    locus = str(locus).strip()
    allele_str = str(allele_str).strip()

    # First: strict string match
    val = freq_dict.get((locus, allele_str))
    if val is not None:
        return val

    # Second: exact numeric match (handles 15 vs 15.0)
    try:
        target = float(allele_str)
    except ValueError:
        return None

    subset = allele_freq_df[allele_freq_df['Locus'] == locus]
    matches = subset[subset['Allele_num'] == target]

    if len(matches) == 1:
        return float(matches.iloc[0]['Frequency'])

    # Either no match or ambiguous – treat as missing
    return None

# ---------------------------------------------------------
# 2. Helper: genotype / pattern utilities
# ---------------------------------------------------------
def normalize_genotype(allele_a, allele_b):
    """Return sorted tuple of alleles (as strings) or None if missing."""
    a = None if allele_a is None or allele_a == "" else str(allele_a).strip()
    b = None if allele_b is None or allele_b == "" else str(allele_b).strip()
    if a is None or b is None:
        return None
    return tuple(sorted([a, b]))

def shared_alleles(gen1, gen2):
    if gen1 is None or gen2 is None:
        return set()
    return set(gen1) & set(gen2)

def is_homo(gen):
    return gen is not None and gen[0] == gen[1]

# ---------------------------------------------------------
# 3. Per-locus index functions for each relationship type
# ---------------------------------------------------------
def index_parent_child(locus, gen1, gen2):
    """
    Duo parent–child index (no mutation model):

      - No shared allele            -> 0
      - P vs P (same homo)          -> 1/p
      - P vs PQ (shared P)          -> 1/(2p)
      - PQ vs PQ (same alleles)     -> (p+q+2pq)/(4pq)
      - PQ vs PR (one shared)       -> 1/(4p_shared)
    """
    if gen1 is None or gen2 is None:
        return np.nan

    s = shared_alleles(gen1, gen2)
    if len(s) == 0:
        return 0.0

    homo1, homo2 = is_homo(gen1), is_homo(gen2)
    set1, set2 = set(gen1), set(gen2)

    # P vs P (same homozygous allele)
    if homo1 and homo2:
        if gen1[0] != gen2[0]:
            return 0.0
        p = get_freq(locus, gen1[0])
        return np.nan if p is None or p == 0 else 1.0 / p

    # Both heterozygous
    if not homo1 and not homo2:
        if set1 == set2:
            # PQ vs PQ (same alleles)
            a, b = sorted(set1)
            p = get_freq(locus, a)
            q = get_freq(locus, b)
            if None in (p, q) or p == 0 or q == 0:
                return np.nan
            return (p + q + 2*p*q) / (4*p*q)
        elif len(s) == 1:
            # PQ vs PR (one shared)
            shared = list(s)[0]
            p = get_freq(locus, shared)
            if p is None or p == 0:
                return np.nan
            return 1.0 / (4.0 * p)
        else:
            return 0.0

    # One homo, one hetero (P vs PQ with 1 shared)
    if homo1 ^ homo2 and len(s) == 1:
        shared = list(s)[0]
        p = get_freq(locus, shared)
        if p is None or p == 0:
            return np.nan
        return 1.0 / (2.0 * p)

    return 0.0

def index_full_sib(locus, gen1, gen2):
    """
    Full sibship index using your table:

      PQ–PQ (same alleles) -> (1+p+q+2pq)/(8pq)
      P–P (same homo)      -> (1+p)^2 / (2p)^2
      P–PQ (shared P)      -> (1+p)/(4p)
      PQ–PR (one shared)   -> (1+2p)/(8p)
      PQ–RS (no shared)    -> 1/4
    """
    if gen1 is None or gen2 is None:
        return np.nan

    s = shared_alleles(gen1, gen2)
    if len(s) == 0:
        return 0.25

    homo1, homo2 = is_homo(gen1), is_homo(gen2)
    set1, set2 = set(gen1), set(gen2)

    # P–P (same homo)
    if homo1 and homo2 and gen1[0] == gen2[0]:
        P = gen1[0]
        p = get_freq(locus, P)
        if p is None or p == 0:
            return np.nan
        return (1 + p)**2 / ((2*p)**2)

    # P–PQ
    if homo1 ^ homo2 and len(s) == 1:
        shared = list(s)[0]
        p = get_freq(locus, shared)
        if p is None or p == 0:
            return np.nan
        return (1 + p) / (4*p)

    # PQ–PQ
    if not homo1 and not homo2:
        if set1 == set2:
            a, b = sorted(set1)
            p = get_freq(locus, a)
            q = get_freq(locus, b)
            if None in (p, q) or p == 0 or q == 0:
                return np.nan
            return (1 + p + q + 2*p*q) / (8*p*q)
        elif len(s) == 1:
            shared = list(s)[0]
            p = get_freq(locus, shared)
            if p is None or p == 0:
                return np.nan
            return (1 + 2*p) / (8*p)
        else:
            return 0.25

    return 0.25

def index_half_sib(locus, gen1, gen2):
    """
    Half-sib index using your table:

      PQ–PQ (same alleles) -> (p+q+4pq)/(8pq)
      P–P (same homo)      -> 2p/(1+p)
      P–PQ (shared P)      -> (1+2p)/(4p)
      PQ–PR (one shared)   -> (1+4p)/(8p)
      PQ–RS (no shared)    -> 1/2
    """
    if gen1 is None or gen2 is None:
        return np.nan

    s = shared_alleles(gen1, gen2)
    if len(s) == 0:
        return 0.5

    homo1, homo2 = is_homo(gen1), is_homo(gen2)
    set1, set2 = set(gen1), set(gen2)

    # P–P same allele
    if homo1 and homo2 and gen1[0] == gen2[0]:
        P = gen1[0]
        p = get_freq(locus, P)
        if p is None or p == 0:
            return np.nan
        return 2*p / (1 + p)

    # P–PQ
    if homo1 ^ homo2 and len(s) == 1:
        shared = list(s)[0]
        p = get_freq(locus, shared)
        if p is None or p == 0:
            return np.nan
        return (1 + 2*p) / (4*p)

    # PQ–PQ
    if not homo1 and not homo2:
        if set1 == set2:
            a, b = sorted(set1)
            p = get_freq(locus, a)
            q = get_freq(locus, b)
            if None in (p, q) or p == 0 or q == 0:
                return np.nan
            return (p + q + 4*p*q) / (8*p*q)
        elif len(s) == 1:
            shared = list(s)[0]
            p = get_freq(locus, shared)
            if p is None or p == 0:
                return np.nan
            return (1 + 4*p) / (8*p)
        else:
            return 0.5

    return 0.5

def index_avuncular(locus, gen1, gen2):
    """
    Avuncular index:
      AI = (PI + 1)/2 at that locus,
      where PI is the parent–child index.
    """
    pi = index_parent_child(locus, gen1, gen2)
    if np.isnan(pi):
        return np.nan
    return (pi + 1.0) / 2.0

REL_FUNCS = {
    'Parent–Child': index_parent_child,
    'Full siblings': index_full_sib,
    'Half siblings': index_half_sib,
    'Avuncular':    index_avuncular,
}

# ---------------------------------------------------------
# 4. Widgets: allele grid with index column
# ---------------------------------------------------------
def make_allele_widgets():
    rows = []
    widgets_dict = {}

    header = widgets.HBox([
        widgets.Label("Locus", layout=widgets.Layout(width='100px')),
        widgets.Label("P1 A", layout=widgets.Layout(width='80px')),
        widgets.Label("P1 B", layout=widgets.Layout(width='80px')),
        widgets.Label("P2 A", layout=widgets.Layout(width='80px')),
        widgets.Label("P2 B", layout=widgets.Layout(width='80px')),
        widgets.Label("Index", layout=widgets.Layout(width='150px')),
    ])
    rows.append(header)

    for locus in locus_names:
        p1a = widgets.Text(placeholder='e.g. 13', layout=widgets.Layout(width='80px'))
        p1b = widgets.Text(placeholder='e.g. 15', layout=widgets.Layout(width='80px'))
        p2a = widgets.Text(placeholder='e.g. 13', layout=widgets.Layout(width='80px'))
        p2b = widgets.Text(placeholder='e.g. 17', layout=widgets.Layout(width='80px'))
        idx_box = widgets.Text(
            value='',
            disabled=True,
            layout=widgets.Layout(width='150px')
        )

        widgets_dict[locus] = (p1a, p1b, p2a, p2b, idx_box)

        row = widgets.HBox([
            widgets.Label(locus, layout=widgets.Layout(width='100px')),
            p1a, p1b, p2a, p2b, idx_box
        ])
        rows.append(row)

    return widgets.VBox(rows), widgets_dict

allele_form, widgets_dict = make_allele_widgets()

# Alleged relationship – this controls the LR formulas
alleged_dropdown = widgets.Dropdown(
    options=list(REL_FUNCS.keys()),
    value='Parent–Child',
    description='Alleged rel.:',
    layout=widgets.Layout(width='350px')
)

compare_button = widgets.Button(
    description="Compare ML vs LR",
    button_style='primary',
    layout=widgets.Layout(width='250px')
)

# Boxes for combined index and probability
combined_index_box = widgets.Text(
    description="Combined index:",
    value='',
    disabled=True,
    layout=widgets.Layout(width='350px')
)

prob_box = widgets.Text(
    description="Probability:",
    value='',
    disabled=True,
    layout=widgets.Layout(width='350px')
)

output_area = widgets.Output()

# ---------------------------------------------------------
# 5. Collect alleles for LR and for ML features
# ---------------------------------------------------------
def collect_genotypes_for_lr():
    result = {}
    for locus, (p1a, p1b, p2a, p2b, _) in widgets_dict.items():
        a1 = p1a.value.strip()
        a2 = p1b.value.strip()
        b1 = p2a.value.strip()
        b2 = p2b.value.strip()
        gen1 = normalize_genotype(a1, a2)
        gen2 = normalize_genotype(b1, b2)
        result[locus] = (gen1, gen2)
    return result

def collect_row_for_ml():
    """
    Build a Series in the same schema as your training df
    so extract_features() can be reused.
    """
    row = {}
    for locus, (p1a, p1b, p2a, p2b, _) in widgets_dict.items():
        for suffix, widget in zip(['_a_p1', '_b_p1', '_a_p2', '_b_p2'],
                                  [p1a, p1b, p2a, p2b]):
            val_str = widget.value.strip()
            if val_str == "":
                val = np.nan
            else:
                try:
                    val = float(val_str)
                except Exception:
                    val = np.nan
            row[f"{locus}{suffix}"] = val
    return pd.Series(row)

# ---------------------------------------------------------
# 6. Button callback: run LR + ML and show comparison
# ---------------------------------------------------------
def on_compare_clicked(b):
    with output_area:
        clear_output()

        rel_label = alleged_dropdown.value
        rel_func = REL_FUNCS[rel_label]

        geno_map = collect_genotypes_for_lr()

        combined_index = 1.0
        used_loci = 0
        zero_flag = False

        print(f"=== LR RESULT: Alleged {rel_label} ===\n")

        for locus in locus_names:
            gen1, gen2 = geno_map[locus]
            idx_box = widgets_dict[locus][4]

            if gen1 is None or gen2 is None:
                locus_index = np.nan
                idx_box.value = ''
            else:
                locus_index = rel_func(locus, gen1, gen2)
                if np.isnan(locus_index):
                    idx_box.value = 'NA'
                else:
                    idx_box.value = f"{locus_index:.4f}"

            # Update combined index
            if gen1 is None or gen2 is None or np.isnan(locus_index):
                continue

            used_loci += 1

            if rel_label == 'Parent–Child' and locus_index == 0.0:
                zero_flag = True

            if not zero_flag:
                combined_index *= locus_index

        if used_loci == 0:
            combined_index = np.nan
            prob = np.nan
            combined_index_box.value = 'NA'
            prob_box.value = 'NA'
            print("No valid loci for LR calculation (both alleles must be entered for P1 and P2).")
        else:
            if zero_flag and rel_label == 'Parent–Child':
                combined_index = 0.0
                prob = 0.0
            else:
                prob = combined_index / (combined_index + 1.0)

            if np.isnan(combined_index):
                combined_index_box.value = 'NA'
                prob_box.value = 'NA'
            else:
                combined_index_box.value = f"{combined_index:.6g}"
                prob_box.value = f"{prob:.6f}"

            print(f"Number of loci used: {used_loci}")
            print(f"Combined index: {combined_index}")
            if not np.isnan(combined_index) and combined_index > 0:
                print(f"log10(index): {np.log10(combined_index):.4f}")
            print(f"Posterior probability (prior 0.5): {prob}")

        # ---- ML side ----
        pair_series = collect_row_for_ml()
        feats = extract_features(pair_series)
        feat_df = pd.DataFrame([feats]).reindex(columns=X.columns, fill_value=0.0)

        pipe_xgb = grid_search_xgb.best_estimator_
        y_pred_idx = pipe_xgb.predict(feat_df)[0]
        y_proba = pipe_xgb.predict_proba(feat_df)[0]
        pred_label = label_encoder.inverse_transform([y_pred_idx])[0]

        print("\n=== ML MODEL RESULT (XGBoost) ===\n")
        print(f"Predicted relationship: {pred_label}\n")
        print("Class probabilities:")
        for i, cls in enumerate(label_encoder.classes_):
            print(f"  {cls:25s}: {y_proba[i]:.4f}")

        print("\n=== COMPARISON SUMMARY ===")
        print(f"Alleged relationship (LR): {rel_label}")
        print(f"Combined LR index: {combined_index}")
        print(f"Posterior probability (LR): {prob}")
        print(f"ML predicted class: {pred_label}")

compare_button.on_click(on_compare_clicked)

# ---------------------------------------------------------
# 7. Display the UI
# ---------------------------------------------------------
print("Enter STR alleles for Person 1 and Person 2 at each locus.")
print("Alleles must match your population frequency file exactly (e.g. '15', '15.3').")
print("Select the alleged relationship – this controls which LR formulas are used.\n")

display(allele_form)
display(alleged_dropdown)
display(widgets.HBox([combined_index_box, prob_box]))
display(compare_button)
display(output_area)



# %% ===== CELL 24 =====
!pip install -q transformers datasets accelerate scikit-learn

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report,
    accuracy_score,
    precision_recall_fscore_support
)
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments
)
from transformers import Trainer
from datasets import Dataset
import torch
import torch.nn as nn
import json



# %% ===== CELL 25 =====
# Path to your SciBERT training CSV
csv_path = "/content/drive/MyDrive/STR/scibert_relationship_data.csv"  # change if needed
df = pd.read_csv(csv_path)

# Combine alleged_relationship + label to match your template logic
df["combo_label"] = df["alleged_relationship"] + "__" + df["label"]

unique_labels = sorted(df["combo_label"].unique())
label2id = {lbl: i for i, lbl in enumerate(unique_labels)}
id2label = {i: lbl for lbl, i in label2id.items()}

df["label_id"] = df["combo_label"].map(label2id)

print("Unique labels:", unique_labels)
print("Label counts:\n", df["combo_label"].value_counts())



# %% ===== CELL 26 =====
train_df, temp_df = train_test_split(
    df,
    test_size=0.3,
    stratify=df["combo_label"],
    random_state=42
)

val_df, test_df = train_test_split(
    temp_df,
    test_size=0.5,
    stratify=temp_df["combo_label"],
    random_state=42
)

len(train_df), len(val_df), len(test_df)



# %% ===== CELL 27 =====
checkpoint = "allenai/scibert_scivocab_uncased"
tokenizer = AutoTokenizer.from_pretrained(checkpoint)

max_length = 256  # should be fine for your structured text

def tokenize_batch(batch):
    return tokenizer(
        batch["input_text"],
        truncation=True,
        padding="max_length",
        max_length=max_length
    )

train_ds = Dataset.from_pandas(train_df[["input_text", "label_id"]])
val_ds   = Dataset.from_pandas(val_df[["input_text", "label_id"]])
test_ds  = Dataset.from_pandas(test_df[["input_text", "label_id"]])

train_ds = train_ds.map(tokenize_batch, batched=True)
val_ds   = val_ds.map(tokenize_batch, batched=True)
test_ds  = test_ds.map(tokenize_batch, batched=True)

train_ds = train_ds.rename_column("label_id", "labels")
val_ds   = val_ds.rename_column("label_id", "labels")
test_ds  = test_ds.rename_column("label_id", "labels")

train_ds.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])
val_ds.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])
test_ds.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])



# %% ===== CELL 28 =====
num_labels = len(unique_labels)

train_label_counts = train_df["label_id"].value_counts().sort_index()
class_counts = train_label_counts.values
class_weights = 1.0 / class_counts
class_weights = class_weights / class_weights.sum() * num_labels  # normalised
class_weights_tensor = torch.tensor(class_weights, dtype=torch.float)
class_weights_tensor



# %% ===== CELL 29 =====
device = "cuda" if torch.cuda.is_available() else "cpu"

class WeightedTrainer(Trainer):
    def __init__(self, class_weights=None, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights.to(device) if class_weights is not None else None

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs.get("labels")
        outputs = model(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"]
        )
        logits = outputs.get("logits")

        if self.class_weights is not None:
            loss_fct = nn.CrossEntropyLoss(weight=self.class_weights)
        else:
            loss_fct = nn.CrossEntropyLoss()

        loss = loss_fct(logits.view(-1, self.model.config.num_labels),
                        labels.view(-1))
        return (loss, outputs) if return_outputs else loss


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)

    acc = accuracy_score(labels, preds)
    precision_macro, recall_macro, f1_macro, _ = precision_recall_fscore_support(
        labels, preds, average="macro", zero_division=0
    )
    precision_w, recall_w, f1_w, _ = precision_recall_fscore_support(
        labels, preds, average="weighted", zero_division=0
    )

    return {
        "accuracy": acc,
        "f1_macro": f1_macro,
        "f1_weighted": f1_w,
        "precision_macro": precision_macro,
        "recall_macro": recall_macro,
        "precision_weighted": precision_w,
        "recall_weighted": recall_w,
    }


# %% ===== CELL 30 =====
def train_and_eval_sciBERT(learning_rate, num_train_epochs):
    model = AutoModelForSequenceClassification.from_pretrained(
        checkpoint,
        num_labels=num_labels,
        id2label=id2label,
        label2id=label2id
    ).to(device)

    output_dir = f"/content/scibert_rel_reports_lr{learning_rate}_ep{num_train_epochs}"

    training_args = TrainingArguments(
        output_dir=output_dir,
        eval_strategy="epoch", # Corrected from evaluation_strategy
        save_strategy="epoch",
        learning_rate=learning_rate,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=16,
        num_train_epochs=num_train_epochs,
        weight_decay=0.01,
        load_best_model_at_end=True,
        metric_for_best_model="f1_macro",
        logging_dir=f"{output_dir}/logs",
        logging_steps=20,
    )

    trainer = WeightedTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        compute_metrics=compute_metrics,
        class_weights=class_weights_tensor
    )

    trainer.train()
    val_metrics = trainer.evaluate(eval_dataset=val_ds)
    print(f"LR={learning_rate}, epochs={num_train_epochs} -> val f1_macro={val_metrics['eval_f1_macro']:.4f}")
    return trainer, val_metrics

search_space = [
    (2e-5, 6),
    (2e-5, 7),
    (3e-5, 6),
    (3e-5, 7),
]

best_trainer = None
best_val_f1 = -1.0
best_cfg = None

for lr, ep in search_space:
    trainer, val_metrics = train_and_eval_sciBERT(lr, ep)
    f1_macro = val_metrics["eval_f1_macro"]
    if f1_macro > best_val_f1:
        best_val_f1 = f1_macro
        best_trainer = trainer
        best_cfg = (lr, ep)

print("Best config:", best_cfg, "with val f1_macro:", best_val_f1)



# %% ===== CELL 31 =====
# ============================================
# SciBERT Training Metrics Visualisation
# (run AFTER best_trainer is selected & evaluated)
# ============================================

import pandas as pd
import matplotlib.pyplot as plt

# Convert Trainer log history to DataFrame
logs = pd.DataFrame(best_trainer.state.log_history)

# ----------------------------
# 1. Training vs Validation Loss
# ----------------------------
train_loss_df = logs[logs["loss"].notna()][["epoch", "loss"]]
val_loss_df   = logs[logs["eval_loss"].notna()][["epoch", "eval_loss"]]

plt.figure(figsize=(8, 5))
plt.plot(train_loss_df["epoch"], train_loss_df["loss"], marker="o", label="Train loss")
plt.plot(val_loss_df["epoch"],   val_loss_df["eval_loss"], marker="s", label="Val loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("SciBERT Training vs Validation Loss")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# ----------------------------
# 2. Validation Accuracy over Epochs
# ----------------------------
val_acc_df = logs[logs["eval_accuracy"].notna()][["epoch", "eval_accuracy"]]

plt.figure(figsize=(6, 4))
plt.plot(val_acc_df["epoch"], val_acc_df["eval_accuracy"], marker="o")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("SciBERT Validation Accuracy per Epoch")
plt.grid(True)
plt.tight_layout()
plt.show()

# ----------------------------
# 3. Validation F1 (macro) over Epochs
# ----------------------------
val_f1_macro_df = logs[logs["eval_f1_macro"].notna()][["epoch", "eval_f1_macro"]]

plt.figure(figsize=(6, 4))
plt.plot(val_f1_macro_df["epoch"], val_f1_macro_df["eval_f1_macro"], marker="o")
plt.xlabel("Epoch")
plt.ylabel("F1 (macro)")
plt.title("SciBERT Validation F1 (Macro) per Epoch")
plt.grid(True)
plt.tight_layout()
plt.show()

# ----------------------------
# 4. Validation F1 (weighted) over Epochs
# ----------------------------
val_f1_weighted_df = logs[logs["eval_f1_weighted"].notna()][["epoch", "eval_f1_weighted"]]

plt.figure(figsize=(6, 4))
plt.plot(val_f1_weighted_df["epoch"], val_f1_weighted_df["eval_f1_weighted"], marker="o")
plt.xlabel("Epoch")
plt.ylabel("F1 (weighted)")
plt.title("SciBERT Validation F1 (Weighted) per Epoch")
plt.grid(True)
plt.tight_layout()
plt.show()



# %% ===== CELL 32 =====



# %% ===== CELL 33 =====
# Evaluate best model on held-out test set
test_metrics = best_trainer.evaluate(eval_dataset=test_ds)
print("Test metrics:", test_metrics)

preds_output = best_trainer.predict(test_ds)
test_logits = preds_output.predictions
test_labels = preds_output.label_ids
test_preds = np.argmax(test_logits, axis=-1)

print(classification_report(
    test_labels,
    test_preds,
    target_names=unique_labels,
    zero_division=0
))

# Save fine-tuned SciBERT
final_model_dir = "/content/scibert_rel_reports_best"
best_trainer.model.save_pretrained(final_model_dir)
tokenizer.save_pretrained(final_model_dir)

with open(f"{final_model_dir}/id2label.json", "w") as f:
    json.dump(id2label, f)

with open(f"{final_model_dir}/label2id.json", "w") as f:
    json.dump(label2id, f)

print("Saved fine-tuned SciBERT to:", final_model_dir)



# %% ===== CELL 34 =====
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
import json

device = "cuda" if torch.cuda.is_available() else "cpu"

scibert_model_dir = "/content/scibert_rel_reports_best"  # adjust path

tokenizer = AutoTokenizer.from_pretrained(scibert_model_dir)
scibert_model = AutoModelForSequenceClassification.from_pretrained(scibert_model_dir).to(device)
scibert_model.eval()

with open(f"{scibert_model_dir}/id2label.json", "r") as f:
    id2label = json.load(f)



# %% ===== CELL 35 =====
TEMPLATES = {
    ("parent_child", "cannot be excluded"): """Parent–Child Conclusion
DNA testing was performed to evaluate a possible parent–child relationship between the tested individuals. A machine-learning relationship classifier, trained on DNA profiles of random, unrelated individuals from the African American population, was applied to the genetic data.

The classifier predicted a parent–child relationship with an accuracy of {accuracy:.1f}%. Based on the genetic findings and the machine-learning evaluation, the alleged individual cannot be excluded as the biological parent of the tested child.

The prediction was based on {num_loci} tested loci, and explainability analysis identified {ib_summary} as the strongest contributor to the relationship prediction.""",

    ("parent_child", "is excluded"): """Parent–Child Conclusion
DNA testing was performed to evaluate a possible parent–child relationship between the tested individuals. A machine-learning relationship classifier, trained on DNA profiles of random, unrelated individuals from the African American population, was applied to the genetic data.

For this case, the alleged relationship of {alleged_class} did not find sufficient support. The classifier predicted {ml_predicted_class} with an accuracy of {accuracy:.1f}%, and genetic inconsistencies were observed at the following loci: {mismatch_list}.

Based on these findings, the alleged individual is excluded as the biological parent of the tested child.""",

    ("half_sibling", "cannot be excluded"): """Half-Sibship Conclusion
DNA testing was performed to evaluate a possible half-sibling relationship between the tested individuals. A machine-learning relationship classifier, trained on DNA profiles of random, unrelated individuals from the African American population, was applied to the genetic data.

The classifier predicted a half-sibling relationship with an accuracy of {accuracy:.1f}%. Based on the genetic findings and the machine-learning evaluation, the alleged individuals cannot be excluded as biological half-siblings.

The prediction was based on {num_loci} tested loci, and explainability analysis identified {ib_summary} as the strongest contributor to the relationship prediction.""",

    ("half_sibling", "is inconclusive"): """Half-Sibship Conclusion
DNA testing was performed to evaluate a possible half-sibling relationship between the tested individuals. A machine-learning relationship classifier, trained on DNA profiles of random, unrelated individuals from the African American population, was applied to the genetic data.

For this case, the alleged relationship of {alleged_class} was inconclusive. The classifier predicted {ml_predicted_class} with an accuracy of {accuracy:.1f}%, which falls within an intermediate range between the laboratory thresholds for clear inclusion and exclusion.

On this basis, the alleged individuals cannot be clearly included or excluded as biological half-siblings, and the result is considered inconclusive. The prediction was based on {num_loci} tested loci, and explainability analysis highlighted {ib_summary} as the main contributor to the model’s decision.""",

    ("half_sibling", "is excluded"): """Half-Sibship Conclusion
DNA testing was performed to evaluate a possible half-sibling relationship between the tested individuals. A machine-learning relationship classifier, trained on DNA profiles of random, unrelated individuals from the African American population, was applied to the genetic data.

For this case, the alleged relationship of {alleged_class} did not find sufficient support. The classifier predicted {ml_predicted_class} with an accuracy of {accuracy:.1f}%, and the observed genetic profiles included allelic combinations inconsistent with half-sibling inheritance at several loci, including {mismatch_list}.

Based on these findings, the alleged individuals are excluded as biological half-siblings.""",

    ("full_sibling", "cannot be excluded"): """Full-Sibship Conclusion
DNA testing was performed to evaluate a possible full-sibling relationship between the tested individuals. A machine-learning relationship classifier, trained on DNA profiles of random, unrelated individuals from the African American population, was applied to the genetic data.

The classifier predicted a full-sibling relationship with an accuracy of {accuracy:.1f}%. Based on the genetic findings and the machine-learning evaluation, the alleged individuals cannot be excluded as biological full-siblings.

The prediction was based on {num_loci} tested loci, and explainability analysis identified {ib_summary} as the strongest contributor to the relationship prediction. These results are interpreted under the assumption that the alleged full-siblings share a common biological parent or parents.""",

    ("full_sibling", "is inconclusive"): """Full-Sibship Conclusion
DNA testing was performed to evaluate a possible full-sibling relationship between the tested individuals. A machine-learning relationship classifier, trained on DNA profiles of random, unrelated individuals from the African American population, was applied to the genetic data.

For this case, the alleged relationship of {alleged_class} was inconclusive. The classifier predicted {ml_predicted_class} with an accuracy of {accuracy:.1f}%, which falls within an intermediate range between the laboratory thresholds for clear inclusion and exclusion.

On this basis, the alleged individuals cannot be clearly included or excluded as biological full-siblings, and the result is considered inconclusive. The prediction was based on {num_loci} tested loci, and explainability analysis highlighted {ib_summary} as the main contributor to the model’s decision. These results are interpreted under the assumption that the alleged full-siblings share a common biological parent or parents.""",

    ("full_sibling", "is excluded"): """Full-Sibship Conclusion
DNA testing was performed to evaluate a possible full-sibling relationship between the tested individuals. A machine-learning relationship classifier, trained on DNA profiles of random, unrelated individuals from the African American population, was applied to the genetic data.

For this case, the alleged relationship of {alleged_class} did not find sufficient support. It predicted {ml_predicted_class} with an accuracy of {accuracy:.1f}%, and the observed genetic profiles showed allelic patterns incompatible with full-sibling inheritance at several loci, including {mismatch_list}.

Based on these findings, the alleged individuals are excluded as biological full-siblings.""",

    ("avuncular", "cannot be excluded"): """Avuncular Relationship Conclusion
DNA testing was performed to evaluate a possible avuncular relationship (aunt/uncle–niece/nephew) between the tested individuals. A machine-learning relationship classifier, trained on DNA profiles of random, unrelated individuals from the African American population, was applied to the genetic data.

The classifier predicted an avuncular relationship with an accuracy of {accuracy:.1f}%. Based on the genetic findings and the machine-learning evaluation, the alleged relative cannot be excluded as a biological aunt/uncle of the tested individual.

The prediction was based on {num_loci} tested loci, and explainability analysis identified {ib_summary} as the strongest contributor to the relationship prediction.""",

    ("avuncular", "is inconclusive"): """Avuncular Relationship Conclusion
DNA testing was performed to evaluate a possible avuncular relationship (aunt/uncle–niece/nephew) between the tested individuals. A machine-learning relationship classifier, trained on DNA profiles of random, unrelated individuals from the African American population, was applied to the genetic data.

For this case, the alleged relationship of {alleged_class} was inconclusive. The classifier predicted {ml_predicted_class} with an accuracy of {accuracy:.1f}%, which lies between the laboratory thresholds for clear inclusion and exclusion.

On this basis, the alleged relative cannot be clearly included or excluded as a biological aunt/uncle, and the result is considered inconclusive. The prediction was based on {num_loci} tested loci, and explainability analysis highlighted {ib_summary} as the main contributor to the model’s decision.""",

    ("avuncular", "is excluded"): """Avuncular Relationship Conclusion
DNA testing was performed to evaluate a possible avuncular relationship (aunt/uncle–niece/nephew) between the tested individuals. A machine-learning relationship classifier, trained on DNA profiles of random, unrelated individuals from the African American population, was applied to the genetic data.

For this case, the alleged relationship of {alleged_class} did not find sufficient support. It predicted {ml_predicted_class} with an accuracy of {accuracy:.1f}%, and the observed genetic profiles included allelic patterns inconsistent with an avuncular relationship at several loci, including {mismatch_list}.

Based on these findings, the alleged relative is excluded as a biological aunt/uncle of the tested individual."""
}


# %% ===== CELL 36 =====
def build_scibert_input_text(
    alleged_relationship,
    predicted_relationship,
    accuracy,
    num_loci,
    top_features,
    ibs_summary,
    mismatch_info,
    population="African American"
) -> str:
    return (
        f"RELATIONSHIP_TYPE: {predicted_relationship}; "
        f"ALLEGED_RELATIONSHIP: {alleged_relationship}; "
        f"PREDICTED_RELATIONSHIP: {predicted_relationship}; "
        f"ACCURACY: {accuracy:.1f}%; "
        f"NUM_LOCI: {num_loci}; "
        f"TOP_FEATURES: {top_features}; "
        f"IBS_SUMMARY: {ibs_summary}; "
        f"MISMATCH_INFO: {mismatch_info}; "
        f"POPULATION: {population}."
    )


def scibert_predict_conclusion(input_text: str):
    enc = tokenizer(
        input_text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=256
    ).to(device)

    with torch.no_grad():
        outputs = scibert_model(**enc)
        logits = outputs.logits
        pred_id = int(torch.argmax(logits, dim=-1).item())

    combo_label = id2label[str(pred_id)] if isinstance(id2label, dict) else id2label[pred_id]
    rel_type, decision_label_internal = combo_label.split("__")
    # Map the internal decision label to the human-readable format
    decision_label = DECISION_LABEL_MAP.get(decision_label_internal, 'unknown') # Use .get with a default for safety

    return rel_type, decision_label


def generate_conclusion_report(
    alleged_relationship,
    predicted_relationship,
    accuracy,
    num_loci,
    ibs_summary,
    mismatch_list,
    top_features
):
    if not mismatch_list:
        mismatch_info = "0 mismatched loci"
        mismatch_list_str = "no mismatched loci"
    else:
        mismatch_info = f"{len(mismatch_list)} mismatched loci: {', '.join(mismatch_list)}"
        mismatch_list_str = ", ".join(mismatch_list)

    input_text = build_scibert_input_text(
        alleged_relationship=alleged_relationship,
        predicted_relationship=predicted_relationship,
        accuracy=accuracy,
        num_loci=num_loci,
        top_features=top_features,
        ibs_summary=ibs_summary,
        mismatch_info=mismatch_info
    )

    rel_type_pred, decision_label = scibert_predict_conclusion(input_text)
    key = (rel_type_pred, decision_label)
    template = TEMPLATES.get(key)

    if template is None:
        return f"No matching template found for {key}.", key

    report = template.format(
        accuracy=accuracy,
        num_loci=num_loci,
        ib_summary=ibs_summary,
        mismatch_list=mismatch_list_str,
        ml_predicted_class=predicted_relationship.replace("_", "-"),
        alleged_class=alleged_relationship.replace("_", "-")
    )
    return report, key



# %% ===== CELL 37 =====
conclusion_box = widgets.Textarea(
    value='',
    placeholder='Conclusion will appear here after prediction',
    description='Conclusion:',
    layout=widgets.Layout(width='100%', height='220px'),
    disabled=True
)



# %% ===== CELL 38 =====
REL_KEY_MAP = {
    'Parent–Child': 'parent_child',
    'Full siblings': 'full_sibling',
    'Half siblings': 'half_sibling',
    'Avuncular': 'avuncular',
}



# %% ===== CELL 39 =====
def on_compare_clicked(b):
    with output_area:
        clear_output()

        rel_label = alleged_dropdown.value
        rel_func = REL_FUNCS[rel_label]

        geno_map = collect_genotypes_for_lr()

        combined_index = 1.0
        used_loci = 0
        zero_flag = False
        mismatch_loci = []  # track loci with index 0.0

        print(f"=== LR RESULT: Alleged {rel_label} ===\n")

        for locus in locus_names:
            gen1, gen2 = geno_map[locus]
            idx_box = widgets_dict[locus][4]

            if gen1 is None or gen2 is None:
                locus_index = np.nan
                idx_box.value = ''
            else:
                locus_index = rel_func(locus, gen1, gen2)
                if np.isnan(locus_index):
                    idx_box.value = 'NA'
                else:
                    idx_box.value = f"{locus_index:.4f}"

            # Update combined index
            if gen1 is None or gen2 is None or np.isnan(locus_index):
                continue

            used_loci += 1

            if locus_index == 0.0:
                mismatch_loci.append(locus)

            if rel_label == 'Parent–Child' and locus_index == 0.0:
                zero_flag = True

            if not zero_flag:
                combined_index *= locus_index

        if used_loci == 0:
            combined_index = np.nan
            prob = np.nan
            combined_index_box.value = 'NA'
            prob_box.value = 'NA'
            print("No valid loci for LR calculation (both alleles must be entered for P1 and P2).")
        else:
            if zero_flag and rel_label == 'Parent–Child':
                combined_index = 0.0
                prob = 0.0
            else:
                prob = combined_index / (combined_index + 1.0)

            if np.isnan(combined_index):
                combined_index_box.value = 'NA'
                prob_box.value = 'NA'
            else:
                combined_index_box.value = f"{combined_index:.6g}"
                prob_box.value = f"{prob:.6f}"

            print(f"Number of loci used: {used_loci}")
            print(f"Combined index: {combined_index}")
            if not np.isnan(combined_index) and combined_index > 0:
                print(f"log10(index): {np.log10(combined_index):.4f}")
            print(f"Posterior probability (prior 0.5): {prob}")

        # ---- ML side (XGBoost) ----
        pair_series = collect_row_for_ml()
        feats = extract_features(pair_series)
        feat_df = pd.DataFrame([feats]).reindex(columns=X.columns, fill_value=0.0)

        pipe_xgb = grid_search_xgb.best_estimator_
        y_pred_idx = pipe_xgb.predict(feat_df)[0]
        y_proba = pipe_xgb.predict_proba(feat_df)[0]
        pred_label = label_encoder.inverse_transform([y_pred_idx])[0]

        print("\n=== ML MODEL RESULT (XGBoost) ===\n")
        print(f"Predicted relationship: {pred_label}\n")
        print("Class probabilities:")
        for i, cls in enumerate(label_encoder.classes_):
            print(f"  {cls:25s}: {y_proba[i]:.4f}")

        print("\n=== COMPARISON SUMMARY ===")
        print(f"Alleged relationship (LR): {rel_label}")
        print(f"Combined LR index: {combined_index}")
        print(f"Posterior probability (LR): {prob}")
        print(f"ML predicted class: {pred_label}")

        # ---- SciBERT report generation ----
        # accuracy from model confidence
        max_proba = float(np.max(y_proba))
        accuracy = max_proba * 100.0

        # alleged relationship in SciBERT-friendly key
        alleged_key = REL_KEY_MAP.get(rel_label, rel_label).lower()

        # simple IBS summary (you can replace this with SHAP-based text)
        ibs_summary = "the pattern of identity-by-state (IBS) sharing across the tested loci"

        # top features from XGBoost feature_importances_ (if available)
        top_features = "IBS features"
        try:
            # try to get underlying XGBClassifier
            if hasattr(pipe_xgb, "named_steps"):
                clf = pipe_xgb.named_steps.get("clf", pipe_xgb)
            else:
                clf = pipe_xgb
            if hasattr(clf, "feature_importances_"):
                importances = clf.feature_importances_
                feat_names = np.array(X.columns)
                top_idx = np.argsort(importances)[::-1][:3]
                top_feat_names = feat_names[top_idx]
                top_features = ", ".join(top_feat_names)
        except Exception:
            pass

        report, key = generate_conclusion_report(
            alleged_relationship=alleged_key,
            predicted_relationship=pred_label,
            accuracy=accuracy,
            num_loci=used_loci,
            ibs_summary=ibs_summary,
            mismatch_list=mismatch_loci,
            top_features=top_features
        )

        print("\n=== SCI-BERT CONCLUSION CLASS ===")
        print(f"SciBERT decision key: {key}\n")

        # Show final report in the UI box
        conclusion_box.value = report



# %% ===== CELL 40 =====
compare_button.on_click(on_compare_clicked)



# %% ===== CELL 41 =====
print("Enter STR alleles for Person 1 and Person 2 at each locus.")
print("Alleles must match your population frequency file exactly (e.g. '15', '15.3').")
print("Select the alleged relationship – this controls which LR formulas are used.\n")

display(allele_form)
display(alleged_dropdown)
display(widgets.HBox([combined_index_box, prob_box]))
display(compare_button)
display(output_area)
display(conclusion_box)  # <-- new report box

