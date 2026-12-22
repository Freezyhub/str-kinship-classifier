"""The research's own conclusion wording, and how a template is chosen.

In the Colab the conclusion is produced in four steps:

  1. the structured facts are flattened into one string
     (``build_scibert_input_text``),
  2. a fine-tuned SciBERT **classifier** reads that string and returns one of
     eleven ``relationship__decision`` labels by argmax over its logits,
  3. the label indexes ``TEMPLATES``, a hand-written dict,
  4. ``str.format`` fills the placeholders.

So SciBERT selects the conclusion; it does not write it. Every word below was
written by the researchers, and the dict is reproduced verbatim from cell 35 of
the notebook. The paper describes the same thing as "an eleven-class classifier
over combined relationship and conclusion categories" and reports 93.0% test
accuracy for it.

That accuracy is why this module can choose the template two ways. A classifier
at 93.0% disagrees with the arithmetic roughly one case in fourteen, and a
report whose conclusion says "cannot be excluded" above a table showing an
index of 0 at eight loci is worse than useless. So:

  * ``decide`` derives the decision from the computed index. It cannot
    contradict the table above it.
  * ``SciBertSelector`` reproduces the research path, and is used only when a
    fine-tuned checkpoint is supplied. When both are available the caller can
    show the two side by side, which is the honest way to present a
    disagreement.
"""

from typing import Dict, Optional, Tuple

from . import paternity as P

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




# The three decisions the research distinguishes.
CANNOT_EXCLUDE = "cannot be excluded"
INCONCLUSIVE = "is inconclusive"
EXCLUDED = "is excluded"

# The research has no parent_child/is inconclusive template: a parent-child
# hypothesis is treated as a two-way decision there.
MISSING_COMBINATIONS = {("parent_child", INCONCLUSIVE)}

# This app's relationship names, in the keys the templates use.
TEMPLATE_KEYS = {
    P.PARENT_CHILD: "parent_child",
    P.FULL_SIBLINGS: "full_sibling",
    P.HALF_SIBLINGS: "half_sibling",
    P.AVUNCULAR: "avuncular",
}

# Where "cannot be excluded" begins. 99% is the figure conventionally quoted
# for a relationship conclusion; below it and above exclusion the laboratory
# phrase is "inconclusive", which is what the research's own template says.
INCLUSION_THRESHOLD = 0.99


def decide(result: "P.CombinedIndex") -> str:
    """Pick the decision from the computed index, not from a model.

    An exclusion is an exclusion: a single locus with an index of 0 makes the
    combined index 0, and no amount of model confidence may soften that.
    """
    if result.is_exclusion:
        return EXCLUDED
    if result.probability is None:
        return INCONCLUSIVE
    return CANNOT_EXCLUDE if result.probability >= INCLUSION_THRESHOLD \
        else INCONCLUSIVE


def _as_key(label: str) -> str:
    """A model label or display name in the templates' vocabulary."""
    text = (label or "").strip().lower().replace("-", "_").replace(" ", "_")
    text = text.replace("\u2013", "_")
    return {
        "parent_child": "parent_child",
        "full_sibs": "full_sibling",
        "full_siblings": "full_sibling",
        "full_sibling": "full_sibling",
        "half_sibs": "half_sibling",
        "half_siblings": "half_sibling",
        "half_sibling": "half_sibling",
        "avuncular": "avuncular",
        "avuncular_(uncle/aunt)": "avuncular",
        "unrelated": "unrelated",
    }.get(text, text)


def template_for(relationship: str, decision: str) -> Optional[str]:
    """The research's template for this combination, or None if it wrote none."""
    key = TEMPLATE_KEYS.get(relationship)
    if key is None:
        return None
    return TEMPLATES.get((key, decision))


def ibs_phrase(features: Optional[Dict[str, float]]) -> str:
    """The ``{ib_summary}`` slot: what drove the prediction.

    The research fills this from SHAP. Without SHAP values to hand the slot is
    filled from the allele sharing actually observed, which is what the SHAP
    ranking in the paper points at anyway - count_ibs0, count_ibs1,
    count_pc_compatible and count_ibs2 were its four strongest features.
    """
    if not features:
        return "the pattern of allele sharing across the panel"
    shared_two = features.get("count_ibs2")
    shared_one = features.get("count_ibs1")
    shared_none = features.get("count_ibs0")
    if shared_two is None or shared_one is None or shared_none is None:
        return "the pattern of allele sharing across the panel"
    return ("allele sharing at %d loci with both alleles in common, %d with "
            "one, and %d with none" % (shared_two, shared_one, shared_none))


def render(result: "P.CombinedIndex",
           accuracy: Optional[float],
           predicted: Optional[str] = None,
           decision: Optional[str] = None,
           features: Optional[Dict[str, float]] = None) -> Optional[str]:
    """Fill the research's template for this case.

    Returns None when the research wrote no template for the combination, so
    the caller can fall back to its own wording rather than print the Colab's
    "No matching template found".
    """
    decision = decision or decide(result)
    template = template_for(result.relationship, decision)
    if template is None:
        return None

    # The inclusion template states, as fact, that the classifier predicted the
    # alleged relationship: "The classifier predicted a half-sibling
    # relationship with an accuracy of ...". The research wrote it for the case
    # where model and allegation agree, and only the exclusion and inconclusive
    # templates carry a {ml_predicted_class} slot for the case where they do
    # not. Using it anyway produces a report that says the model predicted
    # half-siblings directly above a table recording that it predicted
    # avuncular. Fall back instead; the computed wording states both.
    if decision == CANNOT_EXCLUDE and predicted is not None:
        if TEMPLATE_KEYS.get(result.relationship) != _as_key(predicted):
            return None

    mismatches = sorted(result.exclusions)
    return template.format(
        accuracy=100.0 * accuracy if accuracy is not None else float("nan"),
        num_loci=result.used_loci,
        ib_summary=ibs_phrase(features),
        mismatch_list=", ".join(mismatches) if mismatches
        else "no mismatched loci",
        ml_predicted_class=(predicted or result.relationship).replace("_", "-"),
        alleged_class=result.relationship.replace("_", "-"),
    )


class SciBertSelector:
    """The research path: SciBERT picks the template.

    Kept out of the default flow because it needs torch, transformers and the
    fine-tuned checkpoint, and because at 93.0% it can contradict the index
    table. Construct it only when a checkpoint is present.
    """

    def __init__(self, directory: str):
        import json
        import os

        from transformers import (AutoModelForSequenceClassification,
                                  AutoTokenizer)

        self.directory = directory
        self.tokenizer = AutoTokenizer.from_pretrained(directory)
        self.model = AutoModelForSequenceClassification.from_pretrained(directory)
        self.model.eval()
        with open(os.path.join(directory, "id2label.json")) as handle:
            self.id2label = json.load(handle)

    @staticmethod
    def input_text(alleged: str, predicted: str, accuracy: float,
                   num_loci: int, top_features: str, ibs_summary: str,
                   mismatch_info: str,
                   population: str = "African American") -> str:
        """The flattening in cell 36, field for field."""
        return ("RELATIONSHIP_TYPE: %s; ALLEGED_RELATIONSHIP: %s; "
                "PREDICTED_RELATIONSHIP: %s; ACCURACY: %.1f%%; NUM_LOCI: %d; "
                "TOP_FEATURES: %s; IBS_SUMMARY: %s; MISMATCH_INFO: %s; "
                "POPULATION: %s."
                % (predicted, alleged, predicted, accuracy, num_loci,
                   top_features, ibs_summary, mismatch_info, population))

    def predict(self, text: str) -> Tuple[str, str]:
        """Returns (relationship key, decision) by argmax, as the Colab does."""
        import torch

        encoded = self.tokenizer(text, return_tensors="pt", truncation=True,
                                 padding=True, max_length=256)
        with torch.no_grad():
            logits = self.model(**encoded).logits
        predicted_id = int(torch.argmax(logits, dim=-1).item())
        label = self.id2label[str(predicted_id)] \
            if isinstance(self.id2label, dict) else self.id2label[predicted_id]
        relationship, decision = label.split("__")
        return relationship, decision
