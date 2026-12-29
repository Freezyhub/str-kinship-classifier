"""Build demo artefacts so the app runs before the real notebook has.

Trains a small XGBoost model on simulated profiles using the same
family-grouped protocol as the research notebook, and writes the same artefact
files. Everything it produces is marked `demo_artifacts: true`, and the app
displays that prominently, so demo output can never be mistaken for the
research results.

Usage:  python scripts/make_demo_artifacts.py
"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import GroupShuffleSplit, RandomizedSearchCV, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler, label_binarize
from xgboost import XGBClassifier
import joblib

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from kinship import features as F          # noqa: E402
from kinship import lr as LR                # noqa: E402
from kinship import simulate               # noqa: E402
from kinship.calibration import top_label_ece  # noqa: E402

SEED = 42
OUT = os.path.join(ROOT, "artifacts")
os.makedirs(OUT, exist_ok=True)

print("Simulating profiles...")
df = simulate.simulate_dataset(n_families=120, seed=SEED)
loci = F.detect_loci(df.columns)
print("  %d pairs, %d loci" % (len(df), len(loci)))

print("Extracting features...")
X = F.features_frame(df, loci)
X = X.fillna(X.mean())
encoder = LabelEncoder()
y = encoder.fit_transform(df["relationship_type"])
groups = df["p1_id"].str.split("_").str[0].values

# Family-grouped split, matching the notebook's protocol.
train_idx, test_idx = next(
    GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED).split(X, y, groups))
X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
y_train, y_test = y[train_idx], y[test_idx]
g_train = groups[train_idx]
assert not set(g_train) & set(groups[test_idx]), "family leakage"

n_splits = min(5, len(np.unique(g_train)))
folds = list(StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
             .split(X_train, y_train, groups=g_train))

print("Tuning XGBoost on %d folds..." % len(folds))
search = RandomizedSearchCV(
    Pipeline([("scaler", StandardScaler()),
              ("clf", XGBClassifier(objective="multi:softprob", eval_metric="mlogloss",
                                    tree_method="hist", random_state=SEED, n_jobs=1))]),
    {"clf__n_estimators": [100, 200, 300], "clf__max_depth": [2, 3, 4],
     "clf__learning_rate": [0.05, 0.1, 0.2], "clf__subsample": [0.8, 1.0]},
    n_iter=8, scoring="f1_weighted", cv=folds, random_state=SEED, n_jobs=-1)

t0 = time.time()
search.fit(X_train, y_train)
fit_seconds = time.time() - t0

best = search.best_index_
fold_scores = [search.cv_results_["split%d_test_score" % k][best] for k in range(len(folds))]

t_pred = time.perf_counter()
y_prob = search.predict_proba(X_test)
pred_seconds = time.perf_counter() - t_pred
y_pred = search.classes_[np.argmax(y_prob, axis=1)]
y_bin = label_binarize(y_test, classes=np.arange(len(encoder.classes_)))

metrics = {
    "CV_F1_mean":  float(np.mean(fold_scores)),
    "CV_F1_std":   float(np.std(fold_scores)),
    "Accuracy":    float(accuracy_score(y_test, y_pred)),
    "F1_weighted": float(f1_score(y_test, y_pred, average="weighted")),
    "Precision":   float(precision_score(y_test, y_pred, average="weighted", zero_division=0)),
    "Recall":      float(recall_score(y_test, y_pred, average="weighted")),
    "ROC_AUC":     float(roc_auc_score(y_bin, y_prob, average="macro")),
    "PR_AUC":      float(average_precision_score(y_bin, y_prob, average="micro")),
    "Brier":       float(np.mean(np.sum((y_prob - y_bin) ** 2, axis=1))),
    "ECE":         top_label_ece(y_test, y_pred, y_prob),
    "Fit_seconds": float(fit_seconds),
    "Pred_seconds": float(pred_seconds),
}

joblib.dump(search.best_estimator_, os.path.join(OUT, "best_model_pipeline.joblib"))
joblib.dump(encoder, os.path.join(OUT, "label_encoder.joblib"))

pd.DataFrame([dict(Model="XGBoost", **metrics)]).to_csv(
    os.path.join(OUT, "results_all_models.csv"), index=False)
pd.DataFrame({"XGBoost": fold_scores}).rename_axis("fold").to_csv(
    os.path.join(OUT, "fold_scores.csv"))

# Per-class test metrics, so a report can state how often a prediction of
# this particular relationship has been right - an overall accuracy says
# nothing about the class actually predicted.
per_class = pd.DataFrame({
    "Relationship": list(encoder.classes_),
    "Precision": precision_score(y_test, y_pred, average=None,
                                 labels=np.arange(len(encoder.classes_)),
                                 zero_division=0),
    "Recall": recall_score(y_test, y_pred, average=None,
                           labels=np.arange(len(encoder.classes_)),
                           zero_division=0),
    "F1": f1_score(y_test, y_pred, average=None,
                   labels=np.arange(len(encoder.classes_)), zero_division=0),
    "Support": [int((y_test == i).sum()) for i in range(len(encoder.classes_))],
})
per_class.to_csv(os.path.join(OUT, "per_class_metrics.csv"), index=False)

# ---- Benchmark against the classical likelihood ratio -------------------
# Allele frequencies come from the TRAINING pairs only: estimating them on the
# full set would hand the baseline test information and flatter it.
print("Benchmarking against the likelihood ratio...")
freqs = LR.AlleleFrequencies.from_genotypes(df.iloc[train_idx], loci)
bench = LR.benchmark(
    pairs=df.iloc[test_idx],
    truth=df.iloc[test_idx]["relationship_type"],
    model_predictions=[encoder.classes_[i] for i in y_pred],
    freqs=freqs,
    loci=loci,
    model_name="XGBoost (demo)",
)
bench.to_csv(os.path.join(OUT, "lr_benchmark.csv"), index=False)

with open(os.path.join(OUT, "model_card.json"), "w", encoding="utf-8") as fh:
    json.dump({
        "chosen_model": "XGBoost (demo)",
        "demo_artifacts": True,
        "data_is_simulated": True,
        "note": "Demo model trained on simulated profiles so the interface can "
                "be explored. Replace with the research notebook's output.",
        "class_names": list(encoder.classes_),
        "feature_names": list(F.FEATURE_NAMES),
        "locus_names": loci,
        "best_params": {k.replace("clf__", ""): str(v)
                        for k, v in search.best_params_.items()},
        "seed": SEED,
        "n_folds": len(folds),
        "test_size": 0.2,
        "test_metrics": metrics,
    }, fh, indent=2)

print("\nDemo artefacts written to", OUT)
print("  CV F1 %.4f | test F1 %.4f | accuracy %.4f"
      % (metrics["CV_F1_mean"], metrics["F1_weighted"], metrics["Accuracy"]))
print("  LR benchmark (4 collapsed classes):")
for _, row in bench.iterrows():
    print("    %-18s accuracy %.4f | weighted F1 %.4f"
          % (row["Method"], row["Accuracy"], row["F1_weighted"]))
for name in sorted(os.listdir(OUT)):
    print("   ", name)
