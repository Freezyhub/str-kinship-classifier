# STR kinship classification

Given two 24-locus autosomal STR profiles, predict the biological relationship
between the two people - parent-child, full siblings, half siblings, avuncular
(uncle/aunt to nephew/niece), or unrelated - and compare that prediction
against the likelihood ratio that forensic laboratories already use.

Six model families are trained under one shared protocol, and the final model
is picked by a rule written down **before** any results are seen.

> **The data is simulated.** Every profile was generated under Mendelian
> inheritance from allele ranges resembling real STR kits. No casework samples
> were used. Real profiles carry allele drop-out, stutter, mixtures, mutation
> and population structure that the simulation does not reproduce, so every
> accuracy figure here is an **upper bound**, not an estimate of casework
> performance. **Not validated for forensic or legal use.**

![The app's overview page](docs/screenshots/home.jpg)

<sub>Screenshots show the committed **demo** model, which is why the metrics are
modest - it is trained on 960 simulated pairs so the interface runs on
clone.</sub>

**Start here:** [the case study](docs/CASE_STUDY.md) and the [original research results](https://freezyhub.github.io/str-kinship/research/results/). The original study compares eight architectures; the repository's reproducibility notebook implements six model families. The committed demo artifact is a smaller XGBoost model with a different simulated evaluation. Keep the three contexts distinct; original research figures are reported, not independently reproduced here.

## What is in here

```
app.py                 Streamlit entry point - names the four pages
home.py                Project page - the study, and every caveat
views/                 Relationship testing, The research, Code
kinship/               the library the app and the notebook share
  features.py            per-locus comparison -> 16 pair-level features
  lr.py                  classical likelihood ratio (Cotterman IBD)
  model_io.py            artifact loading
  simulate.py            Mendelian profile simulator
  card.py                the project card: project page and portfolio file
  sourcecode.py          reads the Colab record for display; never writes
  ui.py                  shared page furniture
notebooks/
  STR_Kinship_Research.ipynb   the research: all six models, end to end
  make_research_notebook.py    the script that generates that notebook
  smoke_test.py                runs the notebook's logic on synthetic data
tests/                 pytest suite for the feature and LR maths
data/sample_pairs.csv  120 simulated pairs, ready for the batch uploader
artifacts/             demo model, so the app runs before you train anything
huggingface/README.md  the Space card, used when deploying
docs/
  CASE_STUDY.md        the write-up: problem, method, results, limits
  MODEL_CARD.md        intended use, evaluation, known failure modes
  screenshots/         the images in this README
scripts/               demo-artifact builder
```

## Run the app

```bash
pip install -r requirements.txt
streamlit run app.py
```

`requirements.txt` is the app's runtime only. The notebook needs more - shap,
torch, TabNet, PyTorch Geometric - which are in
`notebooks/requirements-research.txt`, kept separate so the deployed app does
not install a deep-learning stack it never imports.

Then open http://localhost:8501. Try **Predict** - load a simulated example,
press Predict relationship - then **Model vs LR** to see the same pair scored
by the classical method.

## Deploy to a Hugging Face Space

Create the Space first at <https://huggingface.co/new-space> - SDK
**Streamlit**, hardware **CPU basic** is enough - then:

```powershell
.\scripts\deploy_space.ps1 -Space <your-username>/str-kinship-classifier
```

```bash
scripts/deploy_space.sh <your-username>/str-kinship-classifier
```

The script clones the Space, copies in only what the app needs (`app.py`,
`views/`, `kinship/`, `artifacts/`, `data/`, `.streamlit/`,
`requirements.txt`), uses `huggingface/README.md` as the Space card, then
commits and pushes. The notebook, tests and docs stay out, so the Space builds
quickly. Git will ask for your Hugging Face username and an access token with
**write** scope.

## Run the research notebook

Open `notebooks/STR_Kinship_Research.ipynb` in Colab on a GPU runtime and run
it top to bottom. It trains SVM, XGBoost, LightGBM, an MLP, TabNet and a GATv2
graph network, then writes its artifacts to the output directory set in the
config cell. Copy those over `artifacts/` and the app shows the real results
instead of the demo ones.

TabNet and GATv2 need a GPU to be practical; the other four run on CPU.

## Method, briefly

1. **Per-locus comparison.** For each of 24 loci, count how many alleles the
   pair shares (IBS 0, 1 or 2), whether they are opposing homozygotes, whether
   the locus is compatible with parent-child inheritance, and the numeric gaps
   between allele repeat counts.
2. **Aggregation.** Those comparisons are summarised into 16 pair-level
   features - counts, proportions, and the mean and spread of the gaps.
3. **Evaluation protocol.** One family-grouped held-out split, and stratified
   family-grouped cross-validation folds computed once and reused by every
   model. Scaling is fitted inside each fold. No family appears on both sides
   of any split, so a model cannot memorise a relative and score it as a
   stranger.
4. **Equal budget.** Each scikit-learn model gets 20 sampled hyper-parameter
   configurations; TabNet and GATv2 get 5, because each fit costs far more.
   That favours the first four, and the notebook says so rather than claiming
   a fair fight.
5. **Selection rule, declared first.** Highest mean CV F1 wins. Anything within
   one standard deviation of the leader counts as tied, and ties are broken on
   stability, then calibration, then explainability, then cost. The rule is
   written in the notebook before a single model is trained.
6. **Significance.** Wilcoxon signed-rank on the fold scores and McNemar's
   exact test on the test predictions, because a gap of a few tenths of a
   point across five folds is usually noise.
7. **A baseline that is not another model.** The chosen model is scored head to
   head against the classical likelihood ratio on the same test pairs, with
   allele frequencies estimated from the training split only. Both are judged
   on four classes, since the LR cannot distinguish half siblings from
   avuncular pairs even in principle and should not be marked down for it.

## What it looks like

**Predict** - a pair in, a calibrated relationship out, with the
identity-by-state evidence that produced it:

![The predict page](docs/screenshots/predict.jpg)

**Model vs LR** - the same pair scored by the classical likelihood ratio.
This is a half-sibling pair, and it shows the limit below in one line:
avuncular and half siblings both score **5.88**, identical to the decimal:

![Model against likelihood ratio](docs/screenshots/model-vs-lr.jpg)

**Model results** - the selection rule, written before the models ran, applied
in the open, and the head-to-head against the classical likelihood ratio:

![The selection rule](docs/screenshots/selection-rule.jpg)

![The likelihood-ratio benchmark](docs/screenshots/lr-benchmark.jpg)

## The limit worth knowing about

Half siblings and avuncular pairs have **identical** Cotterman coefficients:
k0 = 0.5, k1 = 0.5, k2 = 0. With unlinked autosomal STRs they are not
separable - not by this model, not by the likelihood ratio, not by any method
using this evidence alone. Most of the confusion sits in exactly that cell.
Separating them needs linked markers, X-STRs, mitochondrial or Y haplotypes,
or more relatives typed.

The app states this on the page rather than hiding it, because a model that
claimed to tell them apart would be wrong.

## Testing

```bash
pip install pytest
pytest
```

The suite checks the feature maths against hand-worked genotypes, confirms
that simulated relatives produce the IBS patterns inheritance requires, and
asserts the property above - that half-sibling and avuncular likelihood ratios
come out identical.

## Honest limitations

**Demo evaluation status:** older committed demo artifacts contain a placeholder ECE (0.0) and prediction time (0.01 s), not verified calibration or latency. Do not interpret them as measured results. The updated demo builder measures these values on evaluation and must be rerun before publishing replacement metrics. The group IDs are derived from simulated pairs and are not evidence of independence in real forensic data; rerunning with a documented split of both family identifiers and fold-local missing-value imputation is needed before stronger validation claims.

- Simulated data throughout; no drop-out, stutter, mutation or mixtures.
- Allele frequencies are estimated from the simulated set unless you upload a
  real frequency table, so the likelihood ratios are indicative only.
- Independent loci are assumed; real kits include linked markers.
- A single population, no substructure, no theta correction.
- Five relationship classes; real casework includes grandparent-grandchild,
  first cousins and more distant ties.

## Licence

MIT - see [LICENSE](LICENSE).
