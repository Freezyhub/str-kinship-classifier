"""Smoke-test the generated notebook on a small synthetic dataset.

Runs every cell that does not need torch (TabNet / GATv2) or statsmodels,
so the shared protocol, the four sklearn models, the comparison, the
significance test, the selection rule and SHAP all actually execute.
"""
import json, os, sys, tempfile, types
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")

HERE = os.path.dirname(os.path.abspath(__file__))
TMP = tempfile.mkdtemp(prefix="strnb_")

# ------------------------------------------- stub the GPU-only dependencies
# Plain objects, not MagicMock: a Mock defines numpy's dispatch hooks at type
# level, which silently corrupts unrelated scipy calls.
class Dummy:
    def __call__(self, *a, **k):
        return self

    def __getattr__(self, name):
        return self

    def __getitem__(self, key):
        return self

    def __bool__(self):
        return False

    def __repr__(self):
        return "<dummy>"


def stub_module(name, **attrs):
    mod = types.ModuleType(name)
    for k, v in attrs.items():
        setattr(mod, k, v)
    mod.__getattr__ = lambda n: Dummy()
    sys.modules[name] = mod
    return mod


cuda = types.SimpleNamespace(is_available=lambda: False,
                             manual_seed_all=lambda s: None,
                             get_device_name=lambda i: "stub")
# scipy's array-API support probes sys.modules["torch"] and calls
# isinstance(x, torch.Tensor), so Tensor must be a real class or unrelated
# scipy calls raise TypeError.
stub_module("torch", __version__="stub(not installed locally)",
            manual_seed=lambda s: None, cuda=cuda, save=lambda *a, **k: None,
            no_grad=lambda: Dummy(), long=None, float=None,
            Tensor=type("Tensor", (), {}))
for name in ["torch.nn", "torch.nn.functional", "torch.optim", "torch_geometric",
             "torch_geometric.data", "torch_geometric.loader", "torch_geometric.nn",
             "pytorch_tabnet", "pytorch_tabnet.tab_model",
             "statsmodels", "statsmodels.stats", "statsmodels.stats.contingency_tables"]:
    stub_module(name)

# ------------------------------------------------------- synthetic dataset
LOCI = ["CSF1PO", "D10S1248", "D12S391", "D13S317", "D16S539", "D18S51",
        "D19S433", "D1S1656", "D21S11", "D22S1045", "D2S1338", "D2S441",
        "D3S1358", "D5S818", "D6S1043", "D7S820", "D8S1179", "FGA",
        "Penta_D", "Penta_E", "SE33", "TH01", "TPOX", "vWA"]

rng = np.random.default_rng(0)
N_FAM = 70


def draw():
    return int(rng.integers(6, 30))


def child_of(p_alleles, other_alleles):
    # One allele from each parent, so related pairs really do share alleles.
    return sorted([p_alleles[rng.integers(0, 2)], other_alleles[rng.integers(0, 2)]])


rows = []
pid = 0
for fam in range(1, N_FAM + 1):
    parent = {loc: sorted([draw(), draw()]) for loc in LOCI}
    spouse = {loc: sorted([draw(), draw()]) for loc in LOCI}
    child1 = {loc: child_of(parent[loc], spouse[loc]) for loc in LOCI}
    child2 = {loc: child_of(parent[loc], spouse[loc]) for loc in LOCI}
    other = {loc: sorted([draw(), draw()]) for loc in LOCI}
    half = {loc: child_of(parent[loc], other[loc]) for loc in LOCI}
    sib_of_parent = {loc: sorted([parent[loc][0], draw()]) for loc in LOCI}

    specs = [
        ("parent_child", "family%d_parent" % fam, "family%d_child" % fam, parent, child1),
        ("full_sibs",    "family%d_child" % fam,  "family%d_child2" % fam, child1, child2),
        ("half_sibs",    "family%d_child" % fam,  "family%d_half" % fam,   child1, half),
        ("avuncular",    "family%d_unc" % fam,    "family%d_child" % fam,  sib_of_parent, child1),
    ]
    for rel, p1, p2, a, b in specs:
        pid += 1
        row = {"pair_id": pid, "p1_id": p1, "p2_id": p2, "relationship_type": rel}
        for loc in LOCI:
            row[loc + "_a_p1"], row[loc + "_b_p1"] = a[loc]
            row[loc + "_a_p2"], row[loc + "_b_p2"] = b[loc]
        rows.append(row)

for k in range(N_FAM * 4):
    f1, f2 = rng.choice(np.arange(1, N_FAM + 1), size=2, replace=False)
    pid += 1
    row = {"pair_id": pid, "p1_id": "family%d_parent" % f1,
           "p2_id": "family%d_parent" % f2, "relationship_type": "unrelated"}
    for loc in LOCI:
        row[loc + "_a_p1"], row[loc + "_b_p1"] = sorted([draw(), draw()])
        row[loc + "_a_p2"], row[loc + "_b_p2"] = sorted([draw(), draw()])
    rows.append(row)

fake = pd.DataFrame(rows)
CSV = os.path.join(TMP, "fake.csv")
fake.to_csv(CSV, index=False)
print("synthetic dataset:", fake.shape, "| classes:", dict(fake.relationship_type.value_counts()))

# ------------------------------------------------------------ run the cells
nb = json.load(open(os.path.join(HERE, "STR_Kinship_Research.ipynb"), encoding="utf-8"))

SKIP = ["%pip", "drive.mount", "class GATv2Net", "def train_gnn", "def run_gatv2",
        "def run_tabnet", "mcnemar(", "EDGE_INDEX ="]

# `display` is an IPython builtin, present in Colab but not in plain Python.
g = {"__name__": "__main__", "display": lambda *a, **k: None}
executed = skipped = 0

for i, cell in enumerate(nb["cells"]):
    if cell["cell_type"] != "code":
        continue
    src = "\n".join(cell["source"])

    if any(tok in src for tok in SKIP):
        print("cell %2d  SKIP" % i)
        skipped += 1
        continue

    # Point the notebook at the synthetic data and shrink the workload.
    if "DATA_PATH " in src and "pd.read_csv" not in src:
        src = src.replace('"/content/drive/MyDrive/STR/google_colab_dataset.csv"', repr(CSV))
        src = src.replace('"/content/drive/MyDrive/STR/outputs"', repr(TMP))
        src = src.replace("N_ITER_SKLEARN = 20", "N_ITER_SKLEARN = 4")
        src = src.replace("N_SPLITS_MAX   = 10", "N_SPLITS_MAX   = 4")

    # The McNemar cell also defines runner_up, used nowhere else; the GNN/TabNet
    # runner calls are skipped, so those models are simply absent from RESULTS.
    try:
        exec(compile(src, "<cell %d>" % i, "exec"), g)
        executed += 1
        print("cell %2d  ok" % i)
    except Exception as exc:
        print("\ncell %2d  FAILED: %s: %s" % (i, type(exc).__name__, exc))
        import traceback
        traceback.print_exc()
        if "FOLD_SCORES" in g:
            print("\n--- FOLD_SCORES ---")
            for k, v in g["FOLD_SCORES"].items():
                print("  %-10s %s  dtype=%s" % (k, np.round(v, 6), v.dtype))
        print("\n--- source ---")
        for n, line in enumerate(src.split("\n"), 1):
            print("%3d| %s" % (n, line))
        sys.exit(1)

print("\nexecuted %d cells, skipped %d" % (executed, skipped))

# The chosen model decides which SHAP branch runs, so force the other one too
# and re-run the explainability cells, to check both paths.
SHAP_MARKERS = ["TREE_MODELS =", "shap.summary_plot", "per_class_sv", "shap.plots.waterfall"]
other = "XGBoost" if g.get("CHOSEN") not in ("XGBoost", "LightGBM") else "SVM"
if other in g.get("FITTED", {}):
    print("\n=== second pass: SHAP branch with CHOSEN forced to %s ===" % other)
    g["CHOSEN"] = other
    g["y_pred_best"] = g["TEST_PRED"][other]
    g["y_prob_best"] = g["TEST_PROBA"][other]
    for i, cell in enumerate(nb["cells"]):
        if cell["cell_type"] != "code":
            continue
        src = "\n".join(cell["source"])
        if not any(m in src for m in SHAP_MARKERS):
            continue
        try:
            exec(compile(src, "<cell %d pass2>" % i, "exec"), g)
            print("cell %2d  ok (pass 2)" % i)
        except Exception as exc:
            print("\ncell %2d  FAILED (pass 2): %s: %s" % (i, type(exc).__name__, exc))
            import traceback
            traceback.print_exc()
            sys.exit(1)

res = g.get("results_df")
if res is not None:
    print("\nmodels compared:", list(res["Model"]))
    print(res[["Model", "CV_F1_mean", "CV_F1_std", "F1_weighted", "Brier", "ECE"]].to_string(index=False))
print("\nselected:", g.get("CHOSEN"))
print("artefacts written:", sorted(os.listdir(TMP))[:12])
