"""Loading the trained model and its metadata.

The app expects the artefacts the research notebook writes to its output
folder. If they are absent the app still runs: the pages that need a model say
so and explain how to supply one, rather than crashing.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

from .features import FEATURE_NAMES, RELATIONSHIPS

ARTIFACT_DIR = os.environ.get(
    "KINSHIP_ARTIFACTS",
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "artifacts"),
)

PIPELINE_FILE = "best_model_pipeline.joblib"
ENCODER_FILE = "label_encoder.joblib"
CARD_FILE = "model_card.json"
RESULTS_FILE = "results_all_models.csv"
FOLDS_FILE = "fold_scores.csv"
BENCHMARK_FILE = "lr_benchmark.csv"   # optional: the likelihood-ratio comparison
PER_CLASS_FILE = "per_class_metrics.csv"  # optional: precision/recall per class


@dataclass
class ModelBundle:
    pipeline: object = None
    class_names: list = field(default_factory=lambda: list(RELATIONSHIPS))
    feature_names: list = field(default_factory=lambda: list(FEATURE_NAMES))
    loci: list = field(default_factory=list)
    card: dict = field(default_factory=dict)
    results: Optional[pd.DataFrame] = None
    fold_scores: Optional[pd.DataFrame] = None
    lr_benchmark: Optional[pd.DataFrame] = None
    per_class: Optional[pd.DataFrame] = None
    source_dir: str = ""
    errors: list = field(default_factory=list)

    @property
    def ready(self) -> bool:
        return self.pipeline is not None

    @property
    def model_name(self) -> str:
        return self.card.get("chosen_model", "unknown")

    @property
    def has_benchmark(self) -> bool:
        return self.lr_benchmark is not None and not self.lr_benchmark.empty

    def class_metrics(self, label: str) -> Optional[dict]:
        """Test-set precision, recall and support for one class.

        Precision is the number a report needs: given that the model has
        predicted this relationship, how often that prediction was right.
        Recall answers a different question and is kept alongside it rather
        than confused with it.
        """
        if self.per_class is None or self.per_class.empty:
            return None
        match = self.per_class[self.per_class["Relationship"] == label]
        if match.empty:
            return None
        row = match.iloc[0]
        return {
            "precision": float(row["Precision"]),
            "recall": float(row["Recall"]),
            "support": int(row["Support"]),
        }

    @property
    def is_demo(self) -> bool:
        return bool(self.card.get("demo_artifacts", False))

    def predict_proba(self, features: pd.DataFrame) -> np.ndarray:
        if not self.ready:
            raise RuntimeError("No trained model is loaded.")
        ordered = features.reindex(columns=self.feature_names)
        ordered = ordered.fillna(ordered.mean()).fillna(0.0)
        return np.asarray(self.pipeline.predict_proba(ordered))

    def predict_one(self, features_row: pd.Series) -> dict:
        frame = pd.DataFrame([features_row])
        proba = self.predict_proba(frame)[0]
        order = np.argsort(proba)[::-1]
        return {
            "label": self.class_names[int(order[0])],
            "confidence": float(proba[order[0]]),
            "probabilities": pd.DataFrame({
                "Relationship": [self.class_names[int(i)] for i in order],
                "Probability": [float(proba[int(i)]) for i in order],
            }),
        }


def load_bundle(directory: str = ARTIFACT_DIR) -> ModelBundle:
    """Load whatever is present; record what is not."""
    bundle = ModelBundle(source_dir=directory)

    if not os.path.isdir(directory):
        bundle.errors.append("Artefact folder not found: " + directory)
        return bundle

    try:
        import joblib
    except ImportError:
        bundle.errors.append("joblib is not installed.")
        return bundle

    pipeline_path = os.path.join(directory, PIPELINE_FILE)
    if os.path.exists(pipeline_path):
        try:
            bundle.pipeline = joblib.load(pipeline_path)
        except Exception as exc:
            bundle.errors.append("Could not load %s: %s" % (PIPELINE_FILE, exc))
    else:
        bundle.errors.append("Missing " + PIPELINE_FILE)

    encoder_path = os.path.join(directory, ENCODER_FILE)
    if os.path.exists(encoder_path):
        try:
            bundle.class_names = list(joblib.load(encoder_path).classes_)
        except Exception as exc:
            bundle.errors.append("Could not load the label encoder: %s" % exc)

    card_path = os.path.join(directory, CARD_FILE)
    if os.path.exists(card_path):
        try:
            with open(card_path, encoding="utf-8") as fh:
                bundle.card = json.load(fh)
            bundle.loci = list(bundle.card.get("locus_names", []))
            if bundle.card.get("feature_names"):
                bundle.feature_names = list(bundle.card["feature_names"])
            if bundle.card.get("class_names"):
                bundle.class_names = list(bundle.card["class_names"])
        except Exception as exc:
            bundle.errors.append("Could not read the model card: %s" % exc)

    for attr, filename in (("results", RESULTS_FILE), ("fold_scores", FOLDS_FILE),
                           ("lr_benchmark", BENCHMARK_FILE),
                           ("per_class", PER_CLASS_FILE)):
        path = os.path.join(directory, filename)
        if os.path.exists(path):
            try:
                setattr(bundle, attr, pd.read_csv(path))
            except Exception as exc:
                bundle.errors.append("Could not read %s: %s" % (filename, exc))

    return bundle
