"""Build STR_Kinship_Research.ipynb - a reproducible model-comparison notebook.

All six models from the original 7006.3 notebook are trained on one shared
evaluation protocol so the choice of final model can be justified.
"""
import json
import os

CELLS = []


def md(text):
    CELLS.append({"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").split("\n")})


def code(text):
    CELLS.append({"cell_type": "code", "execution_count": None, "metadata": {},
                  "outputs": [], "source": text.strip("\n").split("\n")})


# ===================================================================== title
md(r'''
# Kinship Classification from STR Profiles — Model Comparison Study

**Task.** Given the 24-locus STR profiles of two individuals, classify their
relationship as one of: `parent_child`, `full_sibs`, `half_sibs`, `avuncular`
or `unrelated`.

**Purpose of this notebook.** The earlier exploratory notebook trained two
models. This notebook trains **all six candidate architectures on one shared
evaluation protocol** and records the evidence used to select a final model:

| Family | Model |
|---|---|
| Kernel | Support Vector Machine (`SVC`) |
| Gradient boosting | XGBoost, LightGBM |
| Neural (dense) | scikit-learn `MLPClassifier`, TabNet |
| Neural (graph) | GATv2 graph attention network |

The selection rule is declared **before** any model is run (Section 6) and
applied mechanically to the cross-validation results in Section 16. Section 17
then benchmarks the winner against the classical likelihood ratio.
''')

# ================================================================ provenance
md(r'''
## 1. Data provenance — please read first

**The dataset used here is simulated, not real casework data.**

Pairs were generated synthetically with family identifiers of the form
`familyN_parent` / `familyN_child`, and Mendelian inheritance was imposed when
constructing related pairs. This has three consequences that any reader of the
results must keep in mind:

1. **Accuracy is optimistic.** Simulated profiles contain none of the noise of
   real forensic data: no allele drop-out or drop-in, no stutter artefacts, no
   degraded or mixed samples, no genotyping error, and no population
   substructure beyond whatever the generating allele frequencies encode.
2. **Headline scores should not be read as casework performance.** They measure
   how well each model recovers the generative process, which is an upper bound
   on real-world performance, not an estimate of it.
3. **Relative comparison is still valid.** Because every model sees exactly the
   same simulated data under the same protocol, the *ranking* of models is
   meaningful even though the absolute numbers are not transferable.

This notebook is a methods study. It is **not** validated for forensic use and
must not be used to support any real identification or legal claim.
''')

# ====================================================================== deps
md("## 2. Environment and reproducibility")

code(r'''
%pip install -q lightgbm xgboost pytorch-tabnet torch-geometric shap statsmodels
''')

code(r'''
import os, sys, json, time, random, warnings
from collections import defaultdict

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

SEED = 42
os.environ["PYTHONHASHSEED"] = str(SEED)
random.seed(SEED)
np.random.seed(SEED)

import torch
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
GPU_NAME = torch.cuda.get_device_name(0) if DEVICE == "cuda" else "CPU"

warnings.filterwarnings("ignore", category=UserWarning)
pd.set_option("display.width", 160)
pd.set_option("display.max_columns", 60)
sns.set_theme(style="whitegrid")

print("python     :", sys.version.split()[0])
print("numpy      :", np.__version__)
print("pandas     :", pd.__version__)
print("torch      :", torch.__version__)
print("device     :", DEVICE, "(" + GPU_NAME + ")")
print("global seed:", SEED)
''')

code(r'''
# scikit-learn and model libraries
from sklearn.preprocessing import StandardScaler, LabelEncoder, label_binarize
from sklearn.model_selection import (GroupShuffleSplit, StratifiedGroupKFold,
                                     RandomizedSearchCV, ParameterSampler)
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (accuracy_score, f1_score, precision_score, recall_score,
                             roc_auc_score, average_precision_score, roc_curve, auc,
                             precision_recall_curve, confusion_matrix,
                             classification_report)

from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from pytorch_tabnet.tab_model import TabNetClassifier

import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader as GeoDataLoader
from torch_geometric.nn import GATv2Conv, global_mean_pool

from scipy.stats import wilcoxon
from statsmodels.stats.contingency_tables import mcnemar

import shap
import joblib

print("libraries loaded")
''')

code(r'''
# ---- Configuration -------------------------------------------------------
DATA_PATH        = "/content/drive/MyDrive/STR/google_colab_dataset.csv"
ALLELE_FREQ_FILE = "/content/drive/MyDrive/STR/Population_frequency.csv"
OUT_DIR          = "/content/drive/MyDrive/STR/outputs"

TEST_SIZE      = 0.20   # held-out fraction, split by family
N_SPLITS_MAX   = 10     # cross-validation folds on the training set
N_ITER_SKLEARN = 20     # tuning budget: sklearn-compatible models
N_ITER_DEEP    = 5      # tuning budget: TabNet and GATv2 (see note in Section 6)
TABNET_EPOCHS  = 200
GNN_EPOCHS     = 150

os.makedirs(OUT_DIR, exist_ok=True)
print("outputs ->", OUT_DIR)
''')

code(r'''
# Mount Google Drive when running on Colab; skip silently elsewhere.
try:
    from google.colab import drive
    drive.mount("/content/drive")
except Exception as exc:
    print("Not running on Colab or Drive already mounted:", exc)
''')

# ====================================================================== data
md("## 3. Load the data")

code(r'''
df = pd.read_csv(DATA_PATH)
print("Pairs loaded :", len(df))
print("Columns      :", df.shape[1])
display(df.head())

print("\nClass distribution:")
print(df["relationship_type"].value_counts())
''')

code(r'''
# Detect STR loci from the column naming convention "<Locus>_a_p1".
locus_names = sorted({c[:-5] for c in df.columns if c.endswith("_a_p1")})
N_LOCI = len(locus_names)
print("Detected", N_LOCI, "STR loci:")
print(", ".join(locus_names))
''')

code(r'''
# ---- Duplicate-profile audit --------------------------------------------
# A profile appearing in more than one pair would let information leak between
# the training and test sets, so this is checked before any modelling.
p1_cols = [c for c in df.columns if c.endswith("_p1")]
p2_cols = [c for c in df.columns if c.endswith("_p2")]

p1_profiles = df[p1_cols].astype(str).agg("-".join, axis=1)
p2_profiles = df[p2_cols].astype(str).agg("-".join, axis=1)
all_profiles = pd.concat([p1_profiles, p2_profiles], ignore_index=True)

dup_mask = all_profiles.duplicated(keep=False)
print("Individual profiles :", len(all_profiles))
print("Repeated profiles   :", int(dup_mask.sum()))
print("Unique duplicates   :", all_profiles[dup_mask].nunique())
if dup_mask.sum() == 0:
    print("\nNo duplicate STR profiles found.")
''')

# ================================================================== features
md(r'''
## 4. Feature engineering

Each pair is summarised by comparing the two profiles locus by locus and then
aggregating across loci. The per-locus comparison is the forensic core of the
method:

- **IBS (identity by state)** — how many of the two alleles the pair shares at
  this locus (0, 1 or 2). The distribution of IBS counts across loci is the
  primary signal separating relationship classes.
- **Opposing homozygotes** — both individuals homozygous for *different*
  alleles. This is impossible for a true parent-child pair and so is a strong
  exclusion signal.
- **Parent-child compatibility** — whether at least one allele is shared, which
  Mendelian inheritance requires at every locus.
- **Allele gaps** — numeric distance between allele repeat counts. Unlike the
  IBS counts these are continuous, and they carry weak information about how
  closely two non-identical alleles are related by repeat length.

The aggregation step produces 16 pair-level features. The same per-locus
function also feeds the graph model in Section 12, which consumes the per-locus
values directly instead of their aggregate.
''')

code(r'''
# Per-locus feature names used by the graph model (Section 12), in a fixed order.
LOCUS_FEATURE_NAMES = ["shared_count", "ibs0", "ibs1", "ibs2",
                       "opp_homozygote", "min_gap", "mean_best_gap", "pc_compatible"]


def compute_locus_features(a1, a2, b1, b2):
    # Compare one locus for person 1 (a1, a2) against person 2 (b1, b2).
    # Returns None when any allele is missing so the locus can be skipped.
    if pd.isna(a1) or pd.isna(a2) or pd.isna(b1) or pd.isna(b2):
        return None

    a1, a2, b1, b2 = float(a1), float(a2), float(b1), float(b2)

    # Shared alleles via multiset intersection of the two sorted allele pairs.
    alleles_p1 = sorted([a1, a2])
    alleles_p2 = sorted([b1, b2])
    shared = 0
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

    # Opposing homozygote: both homozygous but for different alleles.
    opp_hom = 1 if (a1 == a2 and b1 == b2 and a1 != b1) else 0

    # Allele-gap statistics.
    diffs = [abs(x - y) for x in alleles_p1 for y in alleles_p2]
    min_gap = min(diffs)
    best_p1_a1 = min(abs(a1 - b1), abs(a1 - b2))
    best_p1_a2 = min(abs(a2 - b1), abs(a2 - b2))
    best_p2_b1 = min(abs(b1 - a1), abs(b1 - a2))
    best_p2_b2 = min(abs(b2 - a1), abs(b2 - a2))
    mean_best_gap = (best_p1_a1 + best_p1_a2 + best_p2_b1 + best_p2_b2) / 4.0

    return {
        "shared_count":   shared,
        "ibs0":           1 if shared == 0 else 0,
        "ibs1":           1 if shared == 1 else 0,
        "ibs2":           1 if shared == 2 else 0,
        "opp_homozygote": opp_hom,
        "min_gap":        min_gap,
        "mean_best_gap":  mean_best_gap,
        "pc_compatible":  1 if shared >= 1 else 0,
    }


def _locus_alleles(pair_row, locus):
    return (pair_row.get(locus + "_a_p1"), pair_row.get(locus + "_b_p1"),
            pair_row.get(locus + "_a_p2"), pair_row.get(locus + "_b_p2"))
''')

code(r'''
def extract_features(pair_row):
    # Aggregate per-locus comparisons into 16 pair-level features.
    agg = {"ibs0_count": 0, "ibs1_count": 0, "ibs2_count": 0, "opp_hom_count": 0,
           "pc_compatible_count": 0, "missing_loci_count": 0, "total_loci": 0,
           "min_gap_list": [], "mean_best_gap_list": []}

    for locus in locus_names:
        a1, a2, b1, b2 = _locus_alleles(pair_row, locus)
        feats = compute_locus_features(a1, a2, b1, b2)
        if feats is None:
            agg["missing_loci_count"] += 1
            continue
        agg["total_loci"] += 1
        agg["ibs0_count"] += feats["ibs0"]
        agg["ibs1_count"] += feats["ibs1"]
        agg["ibs2_count"] += feats["ibs2"]
        agg["opp_hom_count"] += feats["opp_homozygote"]
        agg["pc_compatible_count"] += feats["pc_compatible"]
        agg["min_gap_list"].append(feats["min_gap"])
        agg["mean_best_gap_list"].append(feats["mean_best_gap"])

    total = agg["total_loci"]
    if total > 0:
        ibs0_prop = agg["ibs0_count"] / total
        ibs1_prop = agg["ibs1_count"] / total
        ibs2_prop = agg["ibs2_count"] / total
        opp_hom_prop = agg["opp_hom_count"] / total
        mean_min_gap = float(np.mean(agg["min_gap_list"]))
        std_min_gap = float(np.std(agg["min_gap_list"]))
        mean_mbg = float(np.mean(agg["mean_best_gap_list"]))
        std_mbg = float(np.std(agg["mean_best_gap_list"]))
    else:
        ibs0_prop = ibs1_prop = ibs2_prop = opp_hom_prop = 0.0
        mean_min_gap = std_min_gap = mean_mbg = std_mbg = np.nan

    return {
        "count_ibs0":            agg["ibs0_count"],
        "count_ibs1":            agg["ibs1_count"],
        "count_ibs2":            agg["ibs2_count"],
        "count_opp_homozygotes": agg["opp_hom_count"],
        "count_pc_compatible":   agg["pc_compatible_count"],
        "pc_inconsistent_loci":  agg["ibs0_count"],
        "total_loci":            total,
        "missing_loci":          agg["missing_loci_count"],
        "prop_ibs0":             ibs0_prop,
        "prop_ibs1":             ibs1_prop,
        "prop_ibs2":             ibs2_prop,
        "prop_opp_homozygotes":  opp_hom_prop,
        "mean_min_gap":          mean_min_gap,
        "std_min_gap":           std_min_gap,
        "mean_best_gap":         mean_mbg,
        "std_best_gap":          std_mbg,
    }


def extract_locus_matrix(pair_row):
    # Per-locus feature matrix of shape (N_LOCI, 8) for the graph model.
    # Missing loci are encoded as all-zero rows.
    mat = np.zeros((N_LOCI, len(LOCUS_FEATURE_NAMES)), dtype=np.float32)
    for k, locus in enumerate(locus_names):
        a1, a2, b1, b2 = _locus_alleles(pair_row, locus)
        feats = compute_locus_features(a1, a2, b1, b2)
        if feats is None:
            continue
        mat[k] = [feats[name] for name in LOCUS_FEATURE_NAMES]
    return mat
''')

code(r'''
t0 = time.time()
features_df = df.apply(lambda row: pd.Series(extract_features(row)), axis=1)
features_df["relationship_type"] = df["relationship_type"]

locus_mats = np.stack([extract_locus_matrix(row) for _, row in df.iterrows()])

print("Feature extraction took %.1fs" % (time.time() - t0))
print("Pair-level feature matrix :", features_df.shape)
print("Per-locus tensor          :", locus_mats.shape, "(pairs, loci, locus-features)")
display(features_df.head())
''')

code(r'''
# ---- Feature audit -------------------------------------------------------
# Two redundancies are kept deliberately, for fidelity with the original
# feature set, but they are documented here so the SHAP results later are not
# misread.
X_audit = features_df.drop(columns=["relationship_type"])

const_cols = [c for c in X_audit.columns if X_audit[c].nunique() <= 1]
print("Constant features (carry no information):", const_cols or "none")

corr = X_audit.corr(numeric_only=True).abs()
pairs = [(a, b, corr.loc[a, b])
         for i, a in enumerate(corr.columns) for b in corr.columns[i + 1:]
         if corr.loc[a, b] > 0.95]
print("\nFeature pairs with |r| > 0.95:")
for a, b, r in sorted(pairs, key=lambda t: -t[2]):
    print("  %-24s %-24s r=%.3f" % (a, b, r))
print("\nNote: pc_inconsistent_loci is defined as the ibs0 count, so it is")
print("identical to count_ibs0 by construction. Tree models will split the")
print("importance between them arbitrarily.")
''')

# ================================================================== protocol
md(r'''
## 5. Evaluation protocol

Every model in this notebook is evaluated under exactly the same protocol. This
is what makes the comparison in Section 13 meaningful.

**Family-grouped splitting.** Relatives share genetic information, so placing
two pairs from the same family on opposite sides of a split would leak the
answer. All splitting is therefore grouped by family identifier, never by row:

- A single held-out **test set** of 20% of pairs (`GroupShuffleSplit`), touched
  only once per model, at the very end.
- **Stratified group k-fold** cross-validation *within* the training set, used
  for all hyper-parameter tuning and for model selection.

**Frozen folds.** The fold indices are computed once and reused by every model,
so differences between models cannot come from a lucky partition.

**No leakage from scaling.** Standardisation is fitted inside each fold, on the
fold's training part only — for the scikit-learn models by placing the scaler in
a `Pipeline`, and for the deep models by explicit fold-wise fitting.
''')

code(r'''
label_encoder = LabelEncoder()
y = label_encoder.fit_transform(features_df["relationship_type"])
CLASS_NAMES = list(label_encoder.classes_)
N_CLASSES = len(CLASS_NAMES)

X = features_df.drop(columns=["relationship_type"])
X = X.fillna(X.mean())
FEATURE_NAMES = list(X.columns)

# Family identifier for each pair. Pairs spanning two families (the unrelated
# pairs) get a combined, order-independent group label.
def get_family_id(person_id):
    return None if pd.isna(person_id) else str(person_id).split("_")[0]

p1_family = df["p1_id"].apply(get_family_id)
p2_family = df["p2_id"].apply(get_family_id)

pair_groups = []
for fam1, fam2 in zip(p1_family, p2_family):
    if fam1 == fam2:
        pair_groups.append(str(fam1))
    else:
        a, b = sorted([str(fam1), str(fam2)])
        pair_groups.append(a + "+" + b)
pair_groups = np.array(pair_groups)

print("Classes :", CLASS_NAMES)
print("Features:", len(FEATURE_NAMES))
print("Groups  :", len(np.unique(pair_groups)), "distinct family groups")
print("Example :", pair_groups[:5], "...", pair_groups[-3:])
''')

code(r'''
# ---- Held-out test split, grouped by family ------------------------------
gss = GroupShuffleSplit(n_splits=1, test_size=TEST_SIZE, random_state=SEED)
train_idx, test_idx = next(gss.split(X, y, groups=pair_groups))

X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
y_train, y_test = y[train_idx], y[test_idx]
group_train, group_test = pair_groups[train_idx], pair_groups[test_idx]
locus_train, locus_test = locus_mats[train_idx], locus_mats[test_idx]

print("Train: %d pairs, %d groups" % (len(X_train), len(np.unique(group_train))))
print("Test : %d pairs, %d groups" % (len(X_test), len(np.unique(group_test))))

# Hard guarantee: no family appears on both sides.
overlap = set(group_train) & set(group_test)
assert not overlap, "Family leakage between train and test: " + str(overlap)
print("\nNo family overlap between train and test.")

print("\nTest-set class counts:")
for name, count in zip(CLASS_NAMES, np.bincount(y_test, minlength=N_CLASSES)):
    print("  %-14s %3d" % (name, count))
''')

code(r'''
# ---- Frozen cross-validation folds --------------------------------------
n_splits = min(N_SPLITS_MAX, int(np.unique(group_train).size))
sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
FOLDS = list(sgkf.split(X_train, y_train, groups=group_train))

print("Frozen", len(FOLDS), "folds, reused by every model.\n")
for k, (tr, va) in enumerate(FOLDS):
    leak = set(group_train[tr]) & set(group_train[va])
    assert not leak, "Family leakage inside fold " + str(k)
    print("  fold %2d: train %3d / val %3d   classes in val: %d"
          % (k, len(tr), len(va), len(np.unique(y_train[va]))))
print("\nNo family leakage inside any fold.")
''')

# ========================================================= selection criteria
md(r'''
## 6. Model-selection rule — declared before any results are seen

Fixing the rule in advance prevents the selection being rationalised after the
fact from whichever number happens to look best.

**Primary criterion.** Highest **mean weighted F1 across the frozen CV folds**.
Weighted F1 is used because the classes are imbalanced (half of all pairs are
`unrelated`), and F1 penalises a model that achieves accuracy by favouring the
majority class.

**Tie-break.** If two models' mean CV F1 are within **one standard deviation**
of each other, they are treated as tied on accuracy, and the winner is the one
that is better on the following, in order:

1. **Stability** — lower standard deviation across folds.
2. **Calibration** — lower multiclass Brier score. Where a predicted
   probability may be reported alongside a conclusion, a well-calibrated
   probability is worth more than a marginally better label.
3. **Explainability** — a model admitting exact per-prediction attribution
   (SHAP `TreeExplainer`) is preferred over one requiring approximation.
4. **Cost** — lower combined training and inference time.

**The test set plays no part in selection.** It is scored once per model purely
to provide an unbiased performance estimate for the model already chosen on CV
evidence.

**A caveat on tuning budget.** The four scikit-learn-compatible models each get
20 sampled hyper-parameter configurations. TabNet and GATv2 get 5, because each
fit is far more expensive. This favours the first four, and any conclusion that
a deep model underperforms must be read with that in mind — it may reflect the
smaller search rather than the architecture.
''')

code(r'''
# ---- Shared result registry and metric helpers --------------------------
RESULTS     = {}   # model name -> dict of metrics
FOLD_SCORES = {}   # model name -> per-fold weighted F1 (for significance tests)
TEST_PRED   = {}   # model name -> predicted labels on the test set
TEST_PROBA  = {}   # model name -> predicted probabilities on the test set
BEST_PARAMS = {}   # model name -> chosen hyper-parameters
FITTED      = {}   # model name -> fitted estimator, where picklable

CLASS_IDS = np.arange(N_CLASSES)


def multiclass_brier(y_true, y_prob):
    # Mean squared error between the predicted probability vector and the
    # one-hot truth. Lower is better; 0 is perfect.
    y_bin = label_binarize(y_true, classes=CLASS_IDS)
    return float(np.mean(np.sum((y_prob - y_bin) ** 2, axis=1)))


def expected_calibration_error(y_true, y_prob, n_bins=10):
    # Top-label ECE: average gap between confidence and accuracy, per bin.
    conf = y_prob.max(axis=1)
    pred = y_prob.argmax(axis=1)
    correct = (pred == y_true).astype(float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.sum():
            ece += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(ece)


def record(name, fold_scores, y_pred, y_prob, params, fit_seconds,
           predict_seconds, estimator=None):
    # Score one model on the held-out test set and add it to the registry.
    y_bin = label_binarize(y_test, classes=CLASS_IDS)
    row = {
        "Model":        name,
        "CV_F1_mean":   float(np.mean(fold_scores)),
        "CV_F1_std":    float(np.std(fold_scores)),
        "Accuracy":     accuracy_score(y_test, y_pred),
        "F1_weighted":  f1_score(y_test, y_pred, average="weighted"),
        "Precision":    precision_score(y_test, y_pred, average="weighted", zero_division=0),
        "Recall":       recall_score(y_test, y_pred, average="weighted"),
        "ROC_AUC":      roc_auc_score(y_bin, y_prob, average="macro"),
        "PR_AUC":       average_precision_score(y_bin, y_prob, average="micro"),
        "Brier":        multiclass_brier(y_test, y_prob),
        "ECE":          expected_calibration_error(y_test, y_prob),
        "Fit_seconds":  float(fit_seconds),
        "Pred_seconds": float(predict_seconds),
    }
    RESULTS[name] = row
    FOLD_SCORES[name] = np.asarray(fold_scores, dtype=float)
    TEST_PRED[name] = np.asarray(y_pred)
    TEST_PROBA[name] = np.asarray(y_prob)
    BEST_PARAMS[name] = params
    if estimator is not None:
        FITTED[name] = estimator

    print("\n=== %s ===" % name)
    print("  CV weighted F1 : %.4f +/- %.4f  (n=%d folds)"
          % (row["CV_F1_mean"], row["CV_F1_std"], len(fold_scores)))
    print("  Test F1        : %.4f    accuracy %.4f" % (row["F1_weighted"], row["Accuracy"]))
    print("  ROC AUC        : %.4f    PR AUC   %.4f" % (row["ROC_AUC"], row["PR_AUC"]))
    print("  Brier          : %.4f    ECE      %.4f" % (row["Brier"], row["ECE"]))
    print("  Time           : fit %.1fs, predict %.3fs" % (fit_seconds, predict_seconds))
    print("  Best params    :", params)
    return row
''')

code(r'''
def run_sklearn_model(name, estimator, param_dist, n_iter=N_ITER_SKLEARN):
    # Tune a scikit-learn-compatible model on the frozen folds, then score it
    # once on the held-out test set.
    #
    # The scaler sits inside the pipeline, so it is refitted on each fold's
    # training part and never sees validation data.
    pipe = Pipeline([("scaler", StandardScaler()), ("clf", estimator)])

    search = RandomizedSearchCV(
        pipe, param_dist, n_iter=n_iter, scoring="f1_weighted",
        cv=FOLDS, random_state=SEED, n_jobs=-1, refit=True, verbose=0,
    )

    t0 = time.time()
    search.fit(X_train, y_train)
    fit_seconds = time.time() - t0

    # Per-fold scores of the winning configuration drive the significance tests.
    best = search.best_index_
    fold_scores = [search.cv_results_["split%d_test_score" % k][best]
                   for k in range(len(FOLDS))]

    t0 = time.time()
    y_pred = search.predict(X_test)
    y_prob = search.predict_proba(X_test)
    predict_seconds = time.time() - t0

    params = {k.replace("clf__", ""): v for k, v in search.best_params_.items()}
    record(name, fold_scores, y_pred, y_prob, params,
           fit_seconds, predict_seconds, estimator=search.best_estimator_)
    return search
''')

# ==================================================================== models
md(r'''
## 7. Support Vector Machine

A kernel method with an RBF or linear kernel. Probabilities come from Platt
scaling (`probability=True`), which internally cross-validates and is therefore
slow but gives usable probability estimates.
''')

code(r'''
svm_grid = {
    "clf__C":      [0.1, 1, 10, 100, 1000],
    "clf__gamma":  ["scale", "auto"],
    "clf__kernel": ["rbf", "linear"],
}
svm_search = run_sklearn_model(
    "SVM",
    SVC(decision_function_shape="ovr", probability=True, random_state=SEED),
    svm_grid,
)
''')

md(r'''
## 8. XGBoost

Gradient-boosted decision trees. Well suited to this feature set: the signal is
largely carried by threshold rules on integer counts (for example "`count_ibs0`
below 3"), which is exactly what trees express naturally.
''')

code(r'''
xgb_grid = {
    "clf__n_estimators":     [100, 200, 300, 500],
    "clf__max_depth":        [2, 3, 4, 6],
    "clf__learning_rate":    [0.01, 0.05, 0.1, 0.2],
    "clf__subsample":        [0.6, 0.8, 1.0],
    "clf__colsample_bytree": [0.6, 0.8, 1.0],
    "clf__min_child_weight": [1, 3, 5],
}
xgb_search = run_sklearn_model(
    "XGBoost",
    XGBClassifier(objective="multi:softprob", num_class=N_CLASSES,
                  eval_metric="mlogloss", tree_method="hist",
                  random_state=SEED, n_jobs=1),
    xgb_grid,
)
''')

md(r'''
## 9. LightGBM

A second gradient-boosting implementation, included to separate "gradient
boosting suits this problem" from "this particular boosting library does".
LightGBM grows trees leaf-wise rather than level-wise, so it can behave quite
differently on small datasets, and `min_child_samples` has to be lowered here
because the training set is small.
''')

code(r'''
lgbm_grid = {
    "clf__n_estimators":      [100, 200, 300, 500],
    "clf__num_leaves":        [7, 15, 31, 63],
    "clf__learning_rate":     [0.01, 0.05, 0.1, 0.2],
    "clf__min_child_samples": [5, 10, 20],
    "clf__subsample":         [0.6, 0.8, 1.0],
    "clf__colsample_bytree":  [0.6, 0.8, 1.0],
}
lgbm_search = run_sklearn_model(
    "LightGBM",
    LGBMClassifier(objective="multiclass", num_class=N_CLASSES,
                   random_state=SEED, n_jobs=1, verbose=-1),
    lgbm_grid,
)
''')

md(r'''
## 10. Multi-layer perceptron

A conventional dense neural network, included as the simplest neural baseline.
It takes the same 16 aggregated features as the tree and kernel models, so any
difference is attributable to the model class rather than the inputs.
''')

code(r'''
mlp_grid = {
    "clf__hidden_layer_sizes": [(32,), (64,), (128,), (64, 32), (128, 64)],
    "clf__alpha":              [1e-5, 1e-4, 1e-3, 1e-2],
    "clf__learning_rate_init": [1e-3, 5e-3, 1e-2],
    "clf__activation":         ["relu", "tanh"],
}
mlp_search = run_sklearn_model(
    "MLP",
    MLPClassifier(max_iter=2000, early_stopping=True, n_iter_no_change=20,
                  random_state=SEED),
    mlp_grid,
)
''')

md(r'''
## 11. TabNet

An attention-based architecture designed specifically for tabular data. It
learns which features to attend to at each decision step, so in principle it can
discover feature interactions without them being engineered in.

TabNet is not a scikit-learn estimator, so the cross-validation loop is written
out explicitly here. It follows the same frozen folds, and the scaler is fitted
on each fold's training part only.
''')

code(r'''
def run_tabnet(n_iter=N_ITER_DEEP):
    space = {
        "n_d":          [8, 16, 32],
        "n_steps":      [3, 4, 5],
        "gamma":        [1.0, 1.3, 1.5],
        "lambda_sparse":[1e-4, 1e-3],
        "lr":           [1e-2, 2e-2],
    }
    configs = list(ParameterSampler(space, n_iter=n_iter, random_state=SEED))

    def build(cfg):
        return TabNetClassifier(
            n_d=cfg["n_d"], n_a=cfg["n_d"], n_steps=cfg["n_steps"],
            gamma=cfg["gamma"], lambda_sparse=cfg["lambda_sparse"],
            optimizer_params=dict(lr=cfg["lr"]),
            seed=SEED, verbose=0, device_name=DEVICE,
        )

    X_tr_all = X_train.to_numpy(dtype=np.float32)
    X_te_all = X_test.to_numpy(dtype=np.float32)

    t0 = time.time()
    all_scores = []
    for cfg in configs:
        scores = []
        for tr, va in FOLDS:
            scaler = StandardScaler().fit(X_tr_all[tr])
            x_tr = scaler.transform(X_tr_all[tr]).astype(np.float32)
            x_va = scaler.transform(X_tr_all[va]).astype(np.float32)

            model = build(cfg)
            model.fit(x_tr, y_train[tr],
                      eval_set=[(x_va, y_train[va])], eval_metric=["logloss"],
                      max_epochs=TABNET_EPOCHS, patience=20,
                      batch_size=128, virtual_batch_size=64, drop_last=False)
            scores.append(f1_score(y_train[va], model.predict(x_va), average="weighted"))
        all_scores.append(scores)
        print("  cfg %-58s mean F1 %.4f" % (str(cfg), float(np.mean(scores))))

    means = [float(np.mean(s)) for s in all_scores]
    best_i = int(np.argmax(means))
    best_cfg = configs[best_i]
    fold_scores = all_scores[best_i]

    # Refit the winning configuration on the whole training set.
    scaler = StandardScaler().fit(X_tr_all)
    final = build(best_cfg)
    final.fit(scaler.transform(X_tr_all).astype(np.float32), y_train,
              max_epochs=TABNET_EPOCHS, patience=0,
              batch_size=128, virtual_batch_size=64, drop_last=False)
    fit_seconds = time.time() - t0

    x_te = scaler.transform(X_te_all).astype(np.float32)
    t0 = time.time()
    y_prob = final.predict_proba(x_te)
    y_pred = y_prob.argmax(axis=1)
    predict_seconds = time.time() - t0

    record("TabNet", fold_scores, y_pred, y_prob, best_cfg, fit_seconds, predict_seconds)
    return final, scaler


tabnet_model, tabnet_scaler = run_tabnet()
''')

md(r'''
## 12. GATv2 graph attention network

### How the graph is built

The other five models see 16 numbers per pair — the per-locus comparisons
already collapsed into counts and means. The graph model is given the
**per-locus detail instead of its summary**, which is the reason for including
it: aggregation may be discarding structure.

Each **pair becomes one graph**:

- **Nodes** — one per STR locus (24 nodes), carrying that locus's 8 comparison
  features (`shared_count`, the three IBS indicators, opposing homozygote,
  `min_gap`, `mean_best_gap`, parent-child compatibility).
- **Edges** — fully connected between loci. The loci used in forensic panels sit
  on different chromosomes, or far enough apart to assort essentially
  independently, so there is no biological adjacency to encode. A complete graph
  lets the attention mechanism learn for itself which loci to weight, rather
  than having a topology imposed on it.
- **Graph label** — the relationship class, so this is graph-level
  classification; two `GATv2Conv` layers are followed by mean pooling over nodes
  and a linear classifier.

**What this design tests.** Mean pooling over a complete graph can approximate
the aggregate features the other models receive, so GATv2 should be able to
match them. If it does better, per-locus structure carries information that
aggregation loses. If it does worse, that is evidence the 16 engineered features
are already sufficient — a useful negative result for a feature-engineering
study, and the kind of finding worth reporting rather than hiding.
''')

code(r'''
# Complete directed graph over the loci, shared by every pair.
_edges = [[i, j] for i in range(N_LOCI) for j in range(N_LOCI) if i != j]
EDGE_INDEX = torch.tensor(np.array(_edges).T, dtype=torch.long)
print("Graph: %d nodes, %d directed edges per pair" % (N_LOCI, EDGE_INDEX.shape[1]))


class GATv2Net(nn.Module):
    def __init__(self, in_dim, hidden, heads, n_classes, dropout):
        super().__init__()
        self.conv1 = GATv2Conv(in_dim, hidden, heads=heads, dropout=dropout)
        self.conv2 = GATv2Conv(hidden * heads, hidden, heads=1, dropout=dropout)
        self.dropout = dropout
        self.lin = nn.Linear(hidden, n_classes)

    def forward(self, x, edge_index, batch):
        x = F.elu(self.conv1(x, edge_index))
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = F.elu(self.conv2(x, edge_index))
        x = global_mean_pool(x, batch)
        x = F.dropout(x, p=self.dropout, training=self.training)
        return self.lin(x)


def make_graphs(mats, labels, mu, sd):
    # Standardise node features with statistics from the training fold only.
    z = (mats - mu) / sd
    return [Data(x=torch.tensor(z[i], dtype=torch.float),
                 edge_index=EDGE_INDEX,
                 y=torch.tensor([int(labels[i])], dtype=torch.long))
            for i in range(len(z))]


def node_stats(mats):
    flat = mats.reshape(-1, mats.shape[-1])
    mu = flat.mean(axis=0)
    sd = flat.std(axis=0)
    sd[sd < 1e-8] = 1.0          # constant node features would divide by zero
    return mu, sd
''')

code(r'''
def train_gnn(train_graphs, val_graphs, cfg, epochs=GNN_EPOCHS, patience=25):
    # Train one GATv2 model; early-stop on validation weighted F1 when a
    # validation set is supplied, otherwise just run the full schedule.
    torch.manual_seed(SEED)
    model = GATv2Net(len(LOCUS_FEATURE_NAMES), cfg["hidden"], cfg["heads"],
                     N_CLASSES, cfg["dropout"]).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    loss_fn = nn.CrossEntropyLoss()

    train_loader = GeoDataLoader(train_graphs, batch_size=64, shuffle=True)
    best_f1, best_state, since = -1.0, None, 0

    for epoch in range(epochs):
        model.train()
        for batch in train_loader:
            batch = batch.to(DEVICE)
            opt.zero_grad()
            out = model(batch.x, batch.edge_index, batch.batch)
            loss = loss_fn(out, batch.y)
            loss.backward()
            opt.step()

        if val_graphs is None:
            continue
        _, pred, truth = gnn_predict(model, val_graphs)
        f1 = f1_score(truth, pred, average="weighted")
        if f1 > best_f1:
            best_f1, since = f1, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            since += 1
            if since >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, best_f1


@torch.no_grad()
def gnn_predict(model, graphs):
    model.eval()
    loader = GeoDataLoader(graphs, batch_size=128, shuffle=False)
    probs, truths = [], []
    for batch in loader:
        batch = batch.to(DEVICE)
        out = model(batch.x, batch.edge_index, batch.batch)
        probs.append(F.softmax(out, dim=1).cpu().numpy())
        truths.append(batch.y.cpu().numpy())
    prob = np.vstack(probs)
    return prob, prob.argmax(axis=1), np.concatenate(truths)
''')

code(r'''
def run_gatv2(n_iter=N_ITER_DEEP):
    space = {
        "hidden":       [32, 64, 128],
        "heads":        [2, 4, 8],
        "dropout":      [0.1, 0.3, 0.5],
        "lr":           [1e-3, 5e-3],
        "weight_decay": [0.0, 1e-4],
    }
    configs = list(ParameterSampler(space, n_iter=n_iter, random_state=SEED))

    t0 = time.time()
    all_scores = []
    for cfg in configs:
        scores = []
        for tr, va in FOLDS:
            mu, sd = node_stats(locus_train[tr])
            g_tr = make_graphs(locus_train[tr], y_train[tr], mu, sd)
            g_va = make_graphs(locus_train[va], y_train[va], mu, sd)
            _, f1 = train_gnn(g_tr, g_va, cfg)
            scores.append(f1)
        all_scores.append(scores)
        print("  cfg %-66s mean F1 %.4f" % (str(cfg), float(np.mean(scores))))

    means = [float(np.mean(s)) for s in all_scores]
    best_i = int(np.argmax(means))
    best_cfg = configs[best_i]
    fold_scores = all_scores[best_i]

    # Refit on the full training set, holding out a slice for early stopping.
    mu, sd = node_stats(locus_train)
    inner_tr, inner_va = FOLDS[0]
    g_tr = make_graphs(locus_train[inner_tr], y_train[inner_tr], mu, sd)
    g_va = make_graphs(locus_train[inner_va], y_train[inner_va], mu, sd)
    final, _ = train_gnn(g_tr, g_va, best_cfg)
    fit_seconds = time.time() - t0

    g_te = make_graphs(locus_test, y_test, mu, sd)
    t0 = time.time()
    y_prob, y_pred, _ = gnn_predict(final, g_te)
    predict_seconds = time.time() - t0

    record("GATv2", fold_scores, y_pred, y_prob, best_cfg, fit_seconds, predict_seconds)
    return final, (mu, sd)


gnn_model, gnn_norm = run_gatv2()
''')

# ================================================================ comparison
md(r'''
## 13. Comparison of all six models

The table is ordered by the primary criterion declared in Section 6 — mean
cross-validation weighted F1 — not by test-set performance.
''')

code(r'''
results_df = (pd.DataFrame(RESULTS).T
              .sort_values("CV_F1_mean", ascending=False)
              .reset_index(drop=True))
numeric = [c for c in results_df.columns if c != "Model"]
results_df[numeric] = results_df[numeric].astype(float)

display(results_df.style
        .format({c: "{:.4f}" for c in numeric if "seconds" not in c.lower()})
        .format({"Fit_seconds": "{:.1f}", "Pred_seconds": "{:.3f}"})
        .background_gradient(subset=["CV_F1_mean", "F1_weighted", "ROC_AUC"], cmap="Blues")
        .background_gradient(subset=["Brier", "ECE"], cmap="Blues_r"))

results_df.to_csv(os.path.join(OUT_DIR, "results_all_models.csv"), index=False)
print("saved results_all_models.csv")
''')

code(r'''
# Per-fold CV scores, which the significance tests in Section 14 consume.
fold_df = pd.DataFrame(FOLD_SCORES)
fold_df.index.name = "fold"
display(fold_df.style.format("{:.4f}"))
fold_df.to_csv(os.path.join(OUT_DIR, "fold_scores.csv"))

fig, ax = plt.subplots(figsize=(9, 5))
order = results_df["Model"].tolist()
sns.boxplot(data=fold_df[order], ax=ax, color="#9ecae1", width=0.55)
sns.stripplot(data=fold_df[order], ax=ax, color="#08306b", size=5, alpha=0.8)
ax.set_title("Cross-validation weighted F1 across %d family-grouped folds" % len(FOLDS),
             fontweight="bold")
ax.set_ylabel("Weighted F1")
ax.set_xlabel("")
plt.xticks(rotation=15)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "cv_f1_distribution.png"), dpi=150)
plt.show()
''')

code(r'''
# Per-class F1 on the test set. The interesting column is the pair
# avuncular / half_sibs, where every model concentrates its errors.
rows = {}
for name in results_df["Model"]:
    rep = classification_report(y_test, TEST_PRED[name], target_names=CLASS_NAMES,
                                output_dict=True, zero_division=0)
    rows[name] = {cls: rep[cls]["f1-score"] for cls in CLASS_NAMES}

per_class = pd.DataFrame(rows).T[CLASS_NAMES]

fig, ax = plt.subplots(figsize=(9, 4.2))
sns.heatmap(per_class, annot=True, fmt=".3f", cmap="Blues", vmin=0.7, vmax=1.0,
            cbar_kws={"label": "F1"}, ax=ax)
ax.set_title("Per-class F1 on the held-out test set", fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "per_class_f1.png"), dpi=150)
plt.show()

display(per_class.style.format("{:.4f}"))
''')

# ============================================================== significance
md(r'''
## 14. Are the differences statistically meaningful?

With scores this close, the honest question is not which model scored highest
but whether the gap is distinguishable from noise. Two tests are reported.

**Wilcoxon signed-rank on the fold scores.** A paired, non-parametric test over
the per-fold weighted F1 values. It is paired because every model saw exactly
the same folds. With only 10 folds the test has low power, so a non-significant
result means "no evidence of a difference", not "the models are equivalent".

Note also that cross-validation fold scores are not independent — the training
sets overlap heavily — so the nominal p-value is anti-conservative. The
Nadeau-Bengio correction addresses this for repeated CV; with a single 10-fold
run, the p-values below are best read as a rough guide.

**McNemar's test on the test set.** Compares two models' predictions pair by
pair on the same 160 test pairs, counting only the cases where they disagree.
The exact binomial version is used because the discordant counts are small.
''')

code(r'''
best_name = results_df.iloc[0]["Model"]
print("Top model by mean CV F1:", best_name, "\n")

print("Wilcoxon signed-rank against %s, over %d folds" % (best_name, len(FOLDS)))
print("-" * 64)
wilcoxon_rows = []
for name in results_df["Model"]:
    if name == best_name:
        continue
    a, b = FOLD_SCORES[best_name], FOLD_SCORES[name]
    diff = a - b
    if np.allclose(diff, 0):
        stat, p, note = np.nan, 1.0, "identical on every fold"
    else:
        stat, p = wilcoxon(a, b)
        note = ""
    wilcoxon_rows.append({"Model": name, "Mean_diff": float(np.mean(diff)),
                          "p_value": float(p)})
    print("  %-10s mean diff %+.4f   p = %.4f  %s"
          % (name, float(np.mean(diff)), p, note))

print("\n(p < 0.05 would suggest a real difference; with 10 folds, treat as indicative.)")
''')

code(r'''
# McNemar's test: the top two models, compared on the same test pairs.
runner_up = results_df.iloc[1]["Model"]
pred_a, pred_b = TEST_PRED[best_name], TEST_PRED[runner_up]
correct_a, correct_b = (pred_a == y_test), (pred_b == y_test)

n01 = int(np.sum(~correct_a & correct_b))   # only the runner-up got it right
n10 = int(np.sum(correct_a & ~correct_b))   # only the top model got it right
table = [[int(np.sum(correct_a & correct_b)), n10],
         [n01, int(np.sum(~correct_a & ~correct_b))]]

print("McNemar: %s vs %s on %d test pairs" % (best_name, runner_up, len(y_test)))
print("  both correct        :", table[0][0])
print("  only %-14s: %d" % (best_name, n10))
print("  only %-14s: %d" % (runner_up, n01))
print("  both wrong          :", table[1][1])

if n01 + n10 == 0:
    print("\n  The two models make identical predictions; no test possible.")
else:
    res = mcnemar(table, exact=True)
    print("\n  p = %.4f" % res.pvalue)
    if res.pvalue >= 0.05:
        print("  No evidence that the two differ on this test set. With only")
        print("  %d discordant pairs the test cannot detect a small difference," % (n01 + n10))
        print("  so the choice should rest on the cross-validation evidence and")
        print("  the secondary criteria, not on this comparison.")
''')

# =============================================================== calibration
md(r'''
## 15. Calibration

A model that reports 95% confidence should be right about 95% of the time. For
any application where the probability is communicated alongside the conclusion,
this matters as much as the accuracy of the label, and the two do not always go
together — a model can rank cases perfectly while being systematically
overconfident.
''')

code(r'''
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

ax = axes[0]
ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="perfect calibration")
for name in results_df["Model"]:
    prob = TEST_PROBA[name]
    conf, pred = prob.max(axis=1), prob.argmax(axis=1)
    correct = (pred == y_test).astype(float)
    edges = np.linspace(0.0, 1.0, 11)
    xs, ys = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.sum() >= 3:
            xs.append(conf[m].mean())
            ys.append(correct[m].mean())
    ax.plot(xs, ys, marker="o", label=name, linewidth=1.6)
ax.set_xlabel("Mean predicted confidence")
ax.set_ylabel("Observed accuracy")
ax.set_title("Reliability curve (top label)", fontweight="bold")
ax.legend(fontsize=8)

ax = axes[1]
cal = results_df[["Model", "Brier", "ECE"]].set_index("Model")
cal.plot(kind="barh", ax=ax, color=["#1f6fb2", "#f2a900"])
ax.set_title("Calibration error (lower is better)", fontweight="bold")
ax.set_xlabel("Score")
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "calibration.png"), dpi=150)
plt.show()

display(cal.style.format("{:.4f}"))
''')

# ================================================================= selection
md(r'''
## 16. Applying the selection rule

The rule from Section 6 is now applied mechanically to the results above. The
code prints the reasoning so the decision can be audited rather than taken on
trust.
''')

code(r'''
def select_model(results, fold_scores):
    # Apply the Section 6 rule and return (chosen model, reasoning lines).
    ranked = results.sort_values("CV_F1_mean", ascending=False).reset_index(drop=True)
    leader = ranked.iloc[0]
    log = []
    log.append("Primary criterion: mean CV weighted F1.")
    log.append("  Leader: %s at %.4f (sd %.4f)."
               % (leader["Model"], leader["CV_F1_mean"], leader["CV_F1_std"]))

    # Anything within one standard deviation of the leader counts as tied.
    threshold = leader["CV_F1_mean"] - leader["CV_F1_std"]
    tied = ranked[ranked["CV_F1_mean"] >= threshold]
    log.append("  Tie band: CV F1 >= %.4f (leader mean minus one sd)." % threshold)

    if len(tied) == 1:
        log.append("  Only %s falls in the band, so it wins outright." % leader["Model"])
        return leader["Model"], log

    log.append("  Tied on the primary criterion: %s." % ", ".join(tied["Model"]))
    log.append("Applying tie-breaks in the declared order:")

    # 1. Stability across folds.
    most_stable = tied.sort_values("CV_F1_std").iloc[0]
    log.append("  1. Stability  - lowest fold sd: %s (%.4f)."
               % (most_stable["Model"], most_stable["CV_F1_std"]))
    stable_band = tied[tied["CV_F1_std"] <= most_stable["CV_F1_std"] * 1.25]
    if len(stable_band) == 1:
        return most_stable["Model"], log

    # 2. Calibration.
    best_cal = stable_band.sort_values("Brier").iloc[0]
    log.append("  2. Calibration - lowest Brier: %s (%.4f)."
               % (best_cal["Model"], best_cal["Brier"]))
    cal_band = stable_band[stable_band["Brier"] <= best_cal["Brier"] * 1.10]
    if len(cal_band) == 1:
        return best_cal["Model"], log

    # 3. Explainability: exact SHAP attribution is available for tree models.
    EXACT_SHAP = {"XGBoost", "LightGBM"}
    explainable = cal_band[cal_band["Model"].isin(EXACT_SHAP)]
    if len(explainable) == 1:
        log.append("  3. Explainability - only %s supports exact SHAP attribution."
                   % explainable.iloc[0]["Model"])
        return explainable.iloc[0]["Model"], log
    if len(explainable) > 1:
        cal_band = explainable
        log.append("  3. Explainability - still tied among: %s."
                   % ", ".join(cal_band["Model"]))

    # 4. Cost.
    cal_band = cal_band.assign(total_time=cal_band["Fit_seconds"] + cal_band["Pred_seconds"])
    cheapest = cal_band.sort_values("total_time").iloc[0]
    log.append("  4. Cost - fastest to train and predict: %s (%.1fs total)."
               % (cheapest["Model"], cheapest["total_time"]))
    return cheapest["Model"], log


CHOSEN, reasoning = select_model(results_df, FOLD_SCORES)

print("SELECTION TRACE")
print("=" * 70)
for line in reasoning:
    print(line)
print("=" * 70)
print("\nSelected model:", CHOSEN)

chosen_row = results_df[results_df["Model"] == CHOSEN].iloc[0]
print("\nHeld-out test performance (not used for selection):")
print("  accuracy %.4f | weighted F1 %.4f | ROC AUC %.4f | PR AUC %.4f"
      % (chosen_row["Accuracy"], chosen_row["F1_weighted"],
         chosen_row["ROC_AUC"], chosen_row["PR_AUC"]))
print("  hyper-parameters:", BEST_PARAMS[CHOSEN])
''')

# ============================================= likelihood-ratio benchmark
md(r'''
## 17. Benchmark against the classical likelihood ratio

Everything so far compares machine-learning models with each other. The
question a forensic reader will ask is different: **does any of this beat the
method laboratories already use?**

The established approach is the **kinship likelihood ratio**. For a stated
hypothesis (say, full siblings) it computes

$$LR = \frac{P(\text{observed genotypes} \mid \text{related as stated})}
            {P(\text{observed genotypes} \mid \text{unrelated})}$$

locus by locus, using **population allele frequencies**, and multiplies across
loci. It involves no learning at all. A rare shared allele counts for far more
than a common one - information the models in this notebook never see, because
their features count how *many* alleles are shared, not how *unusual* those
alleles are.

Three things make the comparison fair:

1. **Frequencies are estimated from the training pairs only.** Using the full
   dataset would leak test information into the baseline and flatter it.
2. **Both methods are scored on the same collapsed label set.** The LR assigns
   `half_sibs` and `avuncular` *identical* IBD coefficients, so it cannot
   distinguish them even in principle. Scoring it on the five-class problem
   would penalise it for a distinction it never claims to make. Both methods
   are therefore evaluated on four classes, with the two second-degree
   relationships merged.
3. **The LR gets an explicit decision rule.** It is a hypothesis test, not a
   classifier: it is turned into one by taking the best-supported hypothesis,
   and calling the pair unrelated when no hypothesis beats that baseline
   (every log10 LR at or below zero).

Collapsing the classes also means the model's accuracy here will read **higher**
than the five-class figures in Section 13 - the hardest distinction has been
removed, for both sides equally.
''')

code(r'''
# ---- Allele frequencies, estimated from the TRAINING pairs only ----------
MIN_FREQ = 5e-4   # floor, so one unseen allele cannot zero out an entire LR

def estimate_allele_frequencies(frame, loci):
    table = {}
    for locus in loci:
        counts = {}
        for col in ["%s_a_p1" % locus, "%s_b_p1" % locus,
                    "%s_a_p2" % locus, "%s_b_p2" % locus]:
            if col not in frame.columns:
                continue
            for allele in frame[col].dropna().astype(float):
                counts[allele] = counts.get(allele, 0.0) + 1.0
        total = sum(counts.values())
        table[locus] = {a: c / total for a, c in counts.items()} if total else {}
    return table


df_train_raw = df.iloc[train_idx]
df_test_raw  = df.iloc[test_idx]
FREQS = estimate_allele_frequencies(df_train_raw, locus_names)

print("Allele frequencies estimated from %d training pairs." % len(df_train_raw))
print("Alleles seen per locus: min %d, median %d, max %d"
      % (min(len(v) for v in FREQS.values()),
         int(np.median([len(v) for v in FREQS.values()])),
         max(len(v) for v in FREQS.values())))
print("""
Caveat. These are estimates from simulated profiles, not a published reference
table, and relatives in the training set make them mildly non-independent. Real
casework would use a validated population database. The LR numbers below are
therefore indicative of the method, not quotable as casework strength.
""")
''')

code(r'''
# ---- The likelihood ratio itself ----------------------------------------
# Cotterman coefficients: the probability that a pair shares 0, 1 or 2 alleles
# identical by descent at a locus. half_sibs and avuncular are identical here,
# which is precisely why they are merged for this comparison.
IBD_COEFFICIENTS = {
    "parent_child":  (0.0,  1.0,  0.0),
    "full_sibs":     (0.25, 0.50, 0.25),
    "second_degree": (0.5,  0.5,  0.0),   # half_sibs and avuncular alike
}
COLLAPSE = {"half_sibs": "second_degree", "avuncular": "second_degree"}
LR_CLASSES = ["full_sibs", "parent_child", "second_degree", "unrelated"]


def _freq(locus, allele):
    return max(FREQS.get(locus, {}).get(float(allele), 0.0), MIN_FREQ)


def locus_lr(g1, g2, locus, relationship):
    # P(genotypes | relationship) / P(genotypes | unrelated) at one locus.
    a1, a2 = g1
    b1, b2 = g2
    if pd.isna(a1) or pd.isna(a2) or pd.isna(b1) or pd.isna(b2):
        return None

    a1, a2, b1, b2 = float(a1), float(a2), float(b1), float(b2)
    k0, k1, k2 = IBD_COEFFICIENTS[relationship]

    pb1, pb2 = _freq(locus, b1), _freq(locus, b2)
    p_g2 = pb1 * pb1 if b1 == b2 else 2.0 * pb1 * pb2   # P(person 2's genotype)

    # One allele shared by descent: it must match one of person 1's, and the
    # other is drawn from the population.
    def transmitted(x):
        return 0.5 * ((a1 == x) + (a2 == x))

    if b1 == b2:
        # Person 2 is homozygous: the inherited allele must be that one, and
        # the other copy is drawn from the population. No factor of 2 - there
        # is only one way to make this genotype, unlike the heterozygous case.
        t = transmitted(b1) * pb1
    else:
        t = transmitted(b1) * pb2 + transmitted(b2) * pb1
    term1 = t / p_g2 if p_g2 > 0 else 0.0

    # Both alleles shared by descent: the genotypes must be identical.
    identical = 1.0 if sorted([a1, a2]) == sorted([b1, b2]) else 0.0
    term2 = identical / p_g2 if p_g2 > 0 else 0.0

    return k0 + k1 * term1 + k2 * term2


def pair_log10_lr(row, relationship):
    # Combined across loci, in log10: 24 loci routinely overflow a float.
    # -inf means at least one locus is impossible under the hypothesis.
    total = 0.0
    for locus in locus_names:
        value = locus_lr((row.get("%s_a_p1" % locus), row.get("%s_b_p1" % locus)),
                         (row.get("%s_a_p2" % locus), row.get("%s_b_p2" % locus)),
                         locus, relationship)
        if value is None:
            continue
        if value <= 0:
            return float("-inf")
        total += np.log10(value)
    return total


def lr_classify(row):
    # Turn the hypothesis test into a classifier: best-supported hypothesis,
    # or unrelated when none of them beats that baseline.
    scores = {rel: pair_log10_lr(row, rel) for rel in IBD_COEFFICIENTS}
    best = max(scores, key=scores.get)
    return ("unrelated" if scores[best] <= 0 else best), scores


print("Likelihood ratio defined for:", ", ".join(IBD_COEFFICIENTS))
''')

code(r'''
# ---- Score every test pair ----------------------------------------------
lr_rows = []
for _, row in df_test_raw.iterrows():
    verdict, scores = lr_classify(row)
    lr_rows.append({"truth": COLLAPSE.get(row["relationship_type"], row["relationship_type"]),
                    "lr_pred": verdict, **scores})

lr_df = pd.DataFrame(lr_rows)

# The chosen model's predictions, collapsed the same way.
model_pred_full = [CLASS_NAMES[i] for i in TEST_PRED[CHOSEN]]
lr_df["model_pred"] = [COLLAPSE.get(p, p) for p in model_pred_full]

print("Scored %d test pairs with both methods.\n" % len(lr_df))
print("Median log10 LR under each hypothesis, by true relationship:")
display(lr_df.groupby("truth")[list(IBD_COEFFICIENTS)].median().round(2))
print("""
Read down the diagonal: the hypothesis matching the truth should score highest.
-inf means an exclusion - at least one locus is impossible under that
hypothesis, which is how the LR rules out parent-child in one step.
""")
''')

code(r'''
# ---- Head to head --------------------------------------------------------
from sklearn.metrics import accuracy_score, f1_score

truth = lr_df["truth"]
scores_table = []
for label, pred in [(CHOSEN, lr_df["model_pred"]), ("Likelihood ratio", lr_df["lr_pred"])]:
    scores_table.append({
        "Method":     label,
        "Accuracy":   accuracy_score(truth, pred),
        "F1_weighted": f1_score(truth, pred, average="weighted", zero_division=0),
        "F1_macro":   f1_score(truth, pred, average="macro", zero_division=0),
    })
head_to_head = pd.DataFrame(scores_table)
head_to_head["N"] = len(lr_df)
display(head_to_head.round(4))

print("\nPer-class F1:\n")
per_class = pd.DataFrame({
    CHOSEN: f1_score(truth, lr_df["model_pred"], average=None,
                     labels=LR_CLASSES, zero_division=0),
    "Likelihood ratio": f1_score(truth, lr_df["lr_pred"], average=None,
                                 labels=LR_CLASSES, zero_division=0),
}, index=LR_CLASSES)
display(per_class.round(3))

# The app reads this exact shape from lr_benchmark.csv, so assemble it here:
# one row per method, per-class F1 widened into F1_<class> columns.
lr_benchmark_df = head_to_head.copy()
for cls in LR_CLASSES:
    lr_benchmark_df["F1_" + cls] = [per_class.loc[cls, CHOSEN],
                                    per_class.loc[cls, "Likelihood ratio"]]

print("\nWhere each method puts its errors:\n")
print("%s:" % CHOSEN)
print(pd.crosstab(truth, lr_df["model_pred"]))
print("\nLikelihood ratio:")
print(pd.crosstab(truth, lr_df["lr_pred"]))
''')

code(r'''
# ---- Is the difference real? --------------------------------------------
model_ok = (lr_df["model_pred"] == truth).values
lr_ok    = (lr_df["lr_pred"] == truth).values

n10 = int(np.sum(model_ok & ~lr_ok))    # only the model got it right
n01 = int(np.sum(~model_ok & lr_ok))    # only the LR got it right
table = [[int(np.sum(model_ok & lr_ok)), n10],
         [n01, int(np.sum(~model_ok & ~lr_ok))]]

print("McNemar: %s vs the likelihood ratio on %d test pairs" % (CHOSEN, len(lr_df)))
print("  both correct      :", table[0][0])
print("  only the model    :", n10)
print("  only the LR       :", n01)
print("  both wrong        :", table[1][1])

if n01 + n10 == 0:
    print("\n  The two methods agree on every pair; no test possible.")
else:
    res = mcnemar(table, exact=True)
    print("\n  p = %.4f" % res.pvalue)
    print("  %s" % ("A real difference on this test set." if res.pvalue < 0.05
                    else "No evidence of a real difference on this test set."))
''')

code(r'''
# ---- One figure: where the two methods differ ---------------------------
fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))

ax = axes[0]
width = 0.38
positions = np.arange(len(LR_CLASSES))
ax.bar(positions - width / 2, per_class[CHOSEN], width, label=CHOSEN, color="#1f6fb2")
ax.bar(positions + width / 2, per_class["Likelihood ratio"], width,
       label="Likelihood ratio", color="#f2a900")
ax.set_xticks(positions)
ax.set_xticklabels(LR_CLASSES, rotation=20, ha="right")
ax.set_ylabel("F1 (test set)")
ax.set_ylim(0, 1.05)
ax.set_title("Per-class F1: learned model vs classical LR", fontweight="bold")
ax.legend(fontsize=9)

# How separable are the classes on the LR scale alone?
ax = axes[1]
plot_df = lr_df.replace(-np.inf, np.nan)
order = [c for c in LR_CLASSES if c in set(plot_df["truth"])]
sns.boxplot(data=plot_df, x="truth", y="second_degree", order=order, ax=ax,
            color="#cfe0ef")
ax.axhline(0, color="#b00020", linestyle="--", linewidth=1)
ax.set_xlabel("True relationship")
ax.set_ylabel("log10 LR, second-degree hypothesis")
ax.set_title("Second-degree LR by truth (0 = no support)", fontweight="bold")
ax.tick_params(axis="x", rotation=20)

plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "lr_benchmark.png"), dpi=150)
plt.show()
''')

md(r'''
### Reading this comparison honestly

**What a win here does and does not mean.** The data is simulated from the same
generative process the model was trained on, so the model is being scored on
exactly the distribution it learned. The likelihood ratio has no such advantage
- it was derived from population genetics decades before this dataset existed.
A model that edges ahead on simulated data has not been shown to beat the LR on
casework.

**What the LR has that the models do not.** Allele rarity. The LR knows that
two people sharing a one-in-a-thousand allele is far stronger evidence than
sharing a common one; the 16 features in this notebook count sharing without
weighting it. If the LR holds its own despite a frequency table estimated from
a few hundred simulated pairs, that is a strong argument for adding
frequency-weighted features to the model rather than for replacing the LR.

**What the models have that the LR does not.** No stated hypothesis is needed,
no frequency database, and a calibrated probability across all classes at once.
In a screening context - ranking many candidate pairs before anyone states a
hypothesis - that difference matters more than a point of accuracy.

**Both fail in the same place.** Neither can separate half siblings from
avuncular pairs, which is why this section merges them. That limit is in the
evidence, not in either method.
''')

# =================================================== diagnostics for chosen
md("## 18. Diagnostics for the selected model")

code(r'''
y_pred_best = TEST_PRED[CHOSEN]
y_prob_best = TEST_PROBA[CHOSEN]

print("Classification report - %s on the held-out test set\n" % CHOSEN)
print(classification_report(y_test, y_pred_best, target_names=CLASS_NAMES, zero_division=0))

cm = confusion_matrix(y_test, y_pred_best)
fig, ax = plt.subplots(figsize=(6.5, 5.5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, ax=ax, cbar=False)
ax.set_xlabel("Predicted")
ax.set_ylabel("Actual")
ax.set_title("%s - confusion matrix (test set)" % CHOSEN, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "confusion_matrix_best.png"), dpi=150)
plt.show()
''')

code(r'''
# ROC and precision-recall curves, one-vs-rest.
y_test_bin = label_binarize(y_test, classes=CLASS_IDS)
colors = ["#1f77b4", "#ffbf00", "#2ca02c", "#d62728", "#9467bd"]

fig, axes = plt.subplots(1, 2, figsize=(13, 5))

ax = axes[0]
for i, cls in enumerate(CLASS_NAMES):
    fpr, tpr, _ = roc_curve(y_test_bin[:, i], y_prob_best[:, i])
    ax.plot(fpr, tpr, color=colors[i % len(colors)], linewidth=1.8,
            label="%s (AUC=%.3f)" % (cls, auc(fpr, tpr)))
ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="random")
ax.set_xlabel("False positive rate")
ax.set_ylabel("True positive rate")
ax.set_title("%s - ROC curves (test set)" % CHOSEN, fontweight="bold")
ax.legend(fontsize=8, loc="lower right")

ax = axes[1]
for i, cls in enumerate(CLASS_NAMES):
    prec, rec, _ = precision_recall_curve(y_test_bin[:, i], y_prob_best[:, i])
    ap = average_precision_score(y_test_bin[:, i], y_prob_best[:, i])
    ax.plot(rec, prec, color=colors[i % len(colors)], linewidth=1.8,
            label="%s (AP=%.3f)" % (cls, ap))
ax.set_xlabel("Recall")
ax.set_ylabel("Precision")
ax.set_title("%s - precision-recall curves (test set)" % CHOSEN, fontweight="bold")
ax.legend(fontsize=8, loc="lower left")

plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "roc_pr_best.png"), dpi=150)
plt.show()
''')

code(r'''
# Where do the errors fall? Every model concentrates them in the
# second-degree classes, which is expected and worth quantifying.
errors = np.where(y_pred_best != y_test)[0]
print("%s misclassified %d of %d test pairs.\n" % (CHOSEN, len(errors), len(y_test)))

if len(errors):
    err = pd.DataFrame({
        "actual":     [CLASS_NAMES[i] for i in y_test[errors]],
        "predicted":  [CLASS_NAMES[i] for i in y_pred_best[errors]],
        "confidence": y_prob_best[errors].max(axis=1),
    })
    display(err.sort_values("confidence", ascending=False))

    print("\nConfusions by direction:")
    print(err.groupby(["actual", "predicted"]).size().sort_values(ascending=False))

print("""
Interpretation. avuncular (uncle/aunt-nephew/niece) and half_sibs are both
second-degree relationships: both share on average one quarter of their genome,
so their expected IBS distributions across 24 loci are nearly identical. The
two differ only in the *variance* of sharing, which 24 markers cannot resolve
reliably. This limit is a property of the marker panel, not of the model -
separating these classes dependably needs more markers or linkage information.
""")
''')

# ============================================================ explainability
md(r'''
## 19. Explainability

SHAP values attribute each prediction to the individual features. For tree
models the attribution is computed exactly; for other model families the
notebook falls back to a sampling-based explainer, which is slower and
approximate.
''')

code(r'''
TREE_MODELS = {"XGBoost", "LightGBM"}

if CHOSEN in TREE_MODELS and CHOSEN in FITTED:
    pipeline = FITTED[CHOSEN]
    scaler_fitted = pipeline.named_steps["scaler"]
    clf_fitted = pipeline.named_steps["clf"]

    X_test_scaled = pd.DataFrame(scaler_fitted.transform(X_test),
                                 columns=FEATURE_NAMES, index=X_test.index)

    explainer = shap.TreeExplainer(clf_fitted)
    shap_values = explainer.shap_values(X_test_scaled)
    print("SHAP values computed exactly via TreeExplainer.")
    print("shape:", np.array(shap_values).shape)
else:
    print("%s is not a tree model; using KernelExplainer on a background sample."
          % CHOSEN)

    # KernelExplainer is handed a plain function over a numpy array rather than
    # a bound estimator method: shap introspects bound methods and tries to
    # write attributes back onto the estimator, which a Pipeline rejects.
    if CHOSEN in FITTED:
        _estimator = FITTED[CHOSEN]
        def predict_fn(d):
            frame = pd.DataFrame(np.asarray(d, dtype=float), columns=FEATURE_NAMES)
            return _estimator.predict_proba(frame)
    elif CHOSEN == "TabNet":
        def predict_fn(d):
            scaled = tabnet_scaler.transform(np.asarray(d, dtype=np.float32))
            return tabnet_model.predict_proba(scaled.astype(np.float32))
    else:
        predict_fn = None

    if predict_fn is None:
        explainer = shap_values = None
        print("No SHAP explainer available for this model; skipping.")
    else:
        n_bg = min(50, len(X_train))
        background = np.asarray(shap.sample(X_train, n_bg, random_state=SEED), dtype=float)
        sample_df = X_test.iloc[:50]

        explainer = shap.KernelExplainer(predict_fn, background)
        shap_values = explainer.shap_values(np.asarray(sample_df, dtype=float),
                                            nsamples=200, silent=True)
        X_test_scaled = sample_df
        print("SHAP values approximated on %d test pairs (background n=%d)."
              % (len(sample_df), n_bg))
''')

code(r'''
if shap_values is not None:
    shap.summary_plot(shap_values, X_test_scaled, feature_names=FEATURE_NAMES,
                      class_names=CLASS_NAMES, plot_type="bar", show=False)
    plt.title("SHAP feature importance - %s" % CHOSEN, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "shap_importance.png"), dpi=150, bbox_inches="tight")
    plt.show()
''')

code(r'''
# Per-class beeswarm: which features drive each relationship class.
if shap_values is not None:
    arr = np.array(shap_values)
    # Normalise to a list of (n_samples, n_features) arrays, one per class.
    if arr.ndim == 3 and arr.shape[0] == N_CLASSES:
        per_class_sv = [arr[i] for i in range(N_CLASSES)]
    elif arr.ndim == 3:
        per_class_sv = [arr[..., i] for i in range(arr.shape[-1])]
    else:
        per_class_sv = [arr]

    for i, cls in enumerate(CLASS_NAMES[:len(per_class_sv)]):
        shap.summary_plot(per_class_sv[i], X_test_scaled, feature_names=FEATURE_NAMES,
                          show=False, max_display=10)
        plt.title("SHAP - contributions to class '%s'" % cls, fontweight="bold")
        plt.tight_layout()
        plt.savefig(os.path.join(OUT_DIR, "shap_class_%s.png" % cls), dpi=150,
                    bbox_inches="tight")
        plt.show()
''')

code(r'''
# Explain one individual prediction. The original notebook's force_plot call
# failed because SHAP v0.20 requires the base value as the first argument; the
# modern waterfall API is used here instead.
if shap_values is not None:
    idx = 0
    true_cls = int(y_test[idx])
    pred_cls = int(y_pred_best[idx])
    print("Test pair %d - actual: %s, predicted: %s (confidence %.3f)"
          % (idx, CLASS_NAMES[true_cls], CLASS_NAMES[pred_cls], y_prob_best[idx].max()))

    arr = np.array(shap_values)
    if arr.ndim == 3 and arr.shape[0] == N_CLASSES:
        values = arr[pred_cls][idx]
    elif arr.ndim == 3:
        values = arr[idx, :, pred_cls]
    else:
        values = arr[idx]

    base = explainer.expected_value
    base = float(base[pred_cls]) if np.ndim(base) > 0 else float(base)

    shap.plots.waterfall(
        shap.Explanation(values=values, base_values=base,
                         data=X_test_scaled.iloc[idx].values,
                         feature_names=FEATURE_NAMES),
        max_display=12, show=False)
    plt.title("Why the model predicted '%s' for test pair %d" % (CLASS_NAMES[pred_cls], idx),
              fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "shap_waterfall_example.png"), dpi=150,
                bbox_inches="tight")
    plt.show()
''')

# ================================================================= artifacts
md("## 20. Save artefacts")

code(r'''
# Everything the downstream application needs to reproduce a prediction.
artifacts = {
    "chosen_model":     CHOSEN,
    "class_names":      CLASS_NAMES,
    "feature_names":    FEATURE_NAMES,
    "locus_names":      locus_names,
    "best_params":      {k: str(v) for k, v in BEST_PARAMS[CHOSEN].items()},
    "seed":             SEED,
    "n_folds":          len(FOLDS),
    "test_size":        TEST_SIZE,
    "data_is_simulated": True,
    "test_metrics": {k: float(v) for k, v in chosen_row.items() if k != "Model"},
}

with open(os.path.join(OUT_DIR, "model_card.json"), "w") as fh:
    json.dump(artifacts, fh, indent=2)

joblib.dump(label_encoder, os.path.join(OUT_DIR, "label_encoder.joblib"))

# The likelihood-ratio benchmark from Section 17. The app shows it on its
# model-results page when this file is present.
lr_benchmark_df.to_csv(os.path.join(OUT_DIR, "lr_benchmark.csv"), index=False)
lr_df.to_csv(os.path.join(OUT_DIR, "lr_scores_test.csv"), index=False)

if CHOSEN in FITTED:
    joblib.dump(FITTED[CHOSEN], os.path.join(OUT_DIR, "best_model_pipeline.joblib"))
    print("Saved sklearn pipeline for", CHOSEN)
elif CHOSEN == "TabNet":
    tabnet_model.save_model(os.path.join(OUT_DIR, "tabnet_best"))
    joblib.dump(tabnet_scaler, os.path.join(OUT_DIR, "tabnet_scaler.joblib"))
    print("Saved TabNet model and scaler")
elif CHOSEN == "GATv2":
    torch.save({"state_dict": gnn_model.state_dict(),
                "config": BEST_PARAMS["GATv2"],
                "node_mu": gnn_norm[0], "node_sd": gnn_norm[1]},
               os.path.join(OUT_DIR, "gatv2_best.pt"))
    print("Saved GATv2 weights and normalisation statistics")

# Keep every model's pipeline where picklable, for later re-analysis.
for name, est in FITTED.items():
    joblib.dump(est, os.path.join(OUT_DIR, "model_%s.joblib" % name))

print("\nFiles in", OUT_DIR)
for f in sorted(os.listdir(OUT_DIR)):
    print("  ", f)
''')

# ================================================================ conclusion
md(r'''
## 21. Conclusion and limitations

### What was done

Six model families were trained on identical family-grouped splits with frozen
cross-validation folds and comparable tuning budgets. The final model was chosen
by a rule fixed in advance (Section 6), applied to cross-validation evidence
only, with the held-out test set used once per model purely to report an
unbiased estimate.

### Limitations

1. **The data is simulated.** See Section 1. The absolute scores reflect how
   well the models recover a generative process, not forensic performance. No
   conclusion about casework can be drawn from them.
2. **The test set is small.** 160 pairs, around 20 per minority class. A single
   misclassification moves a per-class F1 by several points, and the confidence
   interval on the headline accuracy is wide. Repeated nested cross-validation
   would give a more stable estimate than a single held-out split.
3. **Fold scores are not independent.** Cross-validation training sets overlap,
   so the Wilcoxon p-values in Section 14 are anti-conservative.
4. **The deep models were tuned less.** TabNet and GATv2 received a quarter of
   the search budget of the other four. Their relative ranking is therefore not
   a clean architectural comparison.
5. **Two second-degree classes are not separable here.** `avuncular` and
   `half_sibs` have nearly identical expected allele-sharing, and 24 STR loci
   are too few to resolve the difference in variance between them. This is a
   limit of the marker panel, not of any model.
6. **No external validation.** All results come from one generated dataset. An
   independent dataset, ideally from a different simulator or a real anonymised
   panel, would be needed before any of this could be claimed to generalise.

### Reasonable next steps

- Repeated nested cross-validation, to replace the single split with an interval
  estimate.
- A comparison against the classical likelihood-ratio kinship index computed
  from the population allele frequencies, which is the established method and
  the real baseline this work should be measured against.
- Degradation testing: inject allele drop-out and genotyping error at realistic
  rates and measure how fast performance falls off. This is the most informative
  single experiment left, because robustness to missing and erroneous alleles is
  what separates a method that works on paper from one that works on evidence.
- Probability calibration (Platt or isotonic) on a validation split, if the
  reported probabilities are to be used directly.
''')

# ======================================================================= emit
notebook = {
    "cells": CELLS,
    "metadata": {
        "accelerator": "GPU",
        "colab": {"provenance": [], "gpuType": "T4", "toc_visible": True},
        "kernelspec": {"display_name": "Python 3", "name": "python3"},
        "language_info": {"name": "python"},
    },
    "nbformat": 4,
    "nbformat_minor": 0,
}

out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "STR_Kinship_Research.ipynb")
with open(out, "w", encoding="utf-8") as fh:
    json.dump(notebook, fh, indent=1, ensure_ascii=True)

n_code = sum(1 for c in CELLS if c["cell_type"] == "code")
n_md = sum(1 for c in CELLS if c["cell_type"] == "markdown")
print("Wrote %s" % out)
print("  %d cells (%d code, %d markdown)" % (len(CELLS), n_code, n_md))
