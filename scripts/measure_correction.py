"""Measure what correcting the index arithmetic changed.

The study benchmarks its classifier against a likelihood ratio by scoring
each test pair under every relationship hypothesis and comparing the
favoured hypothesis with the model's prediction. That comparison rests on an
argmax, so the question is not whether the indices moved - they did - but
whether the ordering of the hypotheses moved with them.

This script answers that by scoring the same simulated pairs twice: once with
the formulas as the notebook wrote them (scripts/superseded_formulas.py) and
once with the corrected ones, and writing the result to artifacts/ for the
research page to read.

    python scripts/measure_correction.py

What it is not: a rerun of the study's own 800 pairs. These are profiles
simulated here, under this frequency table and this simulator's assumptions.
The direction and the rough magnitude carry over; the exact figures do not.
"""
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd

import superseded_formulas as OLD
from kinship import paternity as P
from kinship import simulate

ARTIFACTS = os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), "artifacts")

LOCI = list(simulate.DEFAULT_LOCI)

# The likelihood ratio weighs one hypothesis at a time, and half-sibling and
# avuncular pairs carry identical IBD coefficients, so they collapse into one
# second-degree class. Nothing is lost: no autosomal STR evidence separates
# them in the first place.
HYPOTHESES = ["parent_child", "full_sibs", "half_sibs"]
COLLAPSE = {"parent_child": "parent_child", "full_sibs": "full_sibs",
            "half_sibs": "second_degree", "avuncular": "second_degree",
            "unrelated": "unrelated"}
CLASSES = ["parent_child", "full_sibs", "second_degree", "unrelated"]

CORRECTED = {"parent_child": P.index_parent_child,
             "full_sibs": P.index_full_sib,
             "half_sibs": P.index_half_sib}

# The study's scale: 800 balanced pairs, of which 160 are held out.
PAIRS_PER_CLASS = 160
TEST_PAIRS_PER_CLASS = 32


def log10_combined(genotypes, hypothesis, functions, freqs):
    total = 0.0
    for locus in LOCI:
        gen1, gen2 = genotypes[locus]
        value = functions[hypothesis](locus, gen1, gen2, freqs)
        if value is None:
            continue
        if value <= 0:
            return float("-inf")        # excluded under this hypothesis
        total += math.log10(value)
    return total


def favoured(genotypes, functions, freqs):
    """The study's decision rule: the best-supported hypothesis, or unrelated
    when none of them beats a log10 LR of zero."""
    scores = {h: log10_combined(genotypes, h, functions, freqs)
              for h in HYPOTHESES}
    best = max(scores, key=scores.get)
    return "unrelated" if scores[best] <= 0 else COLLAPSE[best]


def build_pairs(per_class):
    pairs = []
    for kind in ("parent_child", "full_sibs", "half_sibs", "avuncular",
                 "unrelated"):
        for index in range(per_class):
            p1, p2 = simulate.simulate_pair(kind, LOCI, seed=index)
            genotypes = {locus: (P.normalize_genotype(*p1[locus]),
                                 P.normalize_genotype(*p2[locus]))
                         for locus in LOCI}
            pairs.append((COLLAPSE[kind], genotypes))
    return pairs


def score(pairs, freqs):
    rows = []
    for truth, genotypes in pairs:
        rows.append((truth,
                     favoured(genotypes, OLD.FUNCTIONS, freqs),
                     favoured(genotypes, CORRECTED, freqs)))
    return pd.DataFrame(rows, columns=["Truth", "Before", "After"])


def summarise(frame, label):
    changed = frame["Before"] != frame["After"]
    return {
        "Set": label,
        "Pairs": len(frame),
        "Changed": int(changed.sum()),
        "Changed share": changed.mean(),
        "Accuracy before": (frame["Before"] == frame["Truth"]).mean(),
        "Accuracy after": (frame["After"] == frame["Truth"]).mean(),
        "Wrong to right": int((changed & (frame["After"] == frame["Truth"])
                               & (frame["Before"] != frame["Truth"])).sum()),
        "Right to wrong": int((changed & (frame["Before"] == frame["Truth"])
                               & (frame["After"] != frame["Truth"])).sum()),
    }


def main():
    freqs = P.AlleleFrequencies.from_csv()

    full = score(build_pairs(PAIRS_PER_CLASS), freqs)
    held_out = score(build_pairs(TEST_PAIRS_PER_CLASS), freqs)

    overall = pd.DataFrame([
        summarise(held_out, "Held-out test set"),
        summarise(full, "All pairs"),
    ])

    by_class = pd.DataFrame([
        {"Relationship": name,
         "Pairs": int((full["Truth"] == name).sum()),
         "Accuracy before": (full[full["Truth"] == name]["Before"] == name).mean(),
         "Accuracy after": (full[full["Truth"] == name]["After"] == name).mean()}
        for name in CLASSES
    ])

    moves = (full[full["Before"] != full["After"]]
             .groupby(["Before", "After"]).size()
             .reset_index(name="Pairs")
             .sort_values("Pairs", ascending=False))

    os.makedirs(ARTIFACTS, exist_ok=True)
    for frame, name in ((overall, "correction_overall.csv"),
                        (by_class, "correction_by_class.csv"),
                        (moves, "correction_moves.csv")):
        frame.to_csv(os.path.join(ARTIFACTS, name), index=False)
        print("  wrote %s" % name)

    print()
    print(overall.to_string(index=False))
    print()
    print(by_class.to_string(index=False))


if __name__ == "__main__":
    main()
