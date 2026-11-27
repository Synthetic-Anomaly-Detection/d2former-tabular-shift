"""B3: provenance filter whose "real" class also contains real BENIGN flows.

Identical to the paper's attack-vs-attack LOGO protocol (pilot_shared/provenance_logo.run_full_logo:
XGBoost, balanced pooled synthetic positives from the 4 seen generators, threshold at 1% FPR on the
calibration real data) except that the real side of training AND calibration is ALL real traffic
(benign + attack) from dev_train / dev_val. Test: catch rate on the unseen generator's attacks, rejection
of real test attacks (RA) and real test benign (RB).
Usage: python benign_aware_provenance.py APA|BCCC
"""
import json, sys
from pathlib import Path
import pandas as pd
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "pilot_shared"))
from provenance_logo import run_full_logo, results_to_csv  # noqa

DS = sys.argv[1]
P = HERE / DS
fc = json.load(open(P / "audit" / "FEATURE_COLS.json"))
FEATURE_COLS, LABEL_COL = fc["feature_cols"], fc["label_col"]
BENIGN = "Benign"
l = DS.lower()
GEN = {"CTGAN": "CTGAN", "TabDDPM": "TabDDPM", "TabDiff": "TabDiff", "TabSyn": "TabSyn", "TabbyFlow": "TabbyFlow-OT"}
syn = {}
for g, d in GEN.items():
    syn[g] = {}
    for v, suf in {"raw": "_raw_labeled.csv", "constraint_valid": "_constraint_valid.csv"}.items():
        p = P / "generators" / d / "output_perclass_devfit" / f"synthetic_{l}_{g.lower()}_devfit_attack{suf}"
        syn[g][v] = pd.read_csv(p) if p.exists() else None

tr = pd.read_csv(P / "splits" / f"{DS}_dev_train.csv")
va = pd.read_csv(P / "splits" / f"{DS}_dev_val.csv")
te = pd.read_csv(P / "splits" / f"{DS}_test.csv")
res = run_full_logo(
    DS,
    tr.reset_index(drop=True),                                    # real side of training: benign + attack
    va.reset_index(drop=True),                                    # calibration: all real validation traffic
    te[te[LABEL_COL] != BENIGN].reset_index(drop=True),           # RA
    te[te[LABEL_COL] == BENIGN].reset_index(drop=True),           # RB
    syn, FEATURE_COLS,
)
(P / "eval").mkdir(exist_ok=True)
results_to_csv(res, P / "eval" / f"{l}_logo_benign_aware.csv")
print("saved", P / "eval" / f"{l}_logo_benign_aware.csv")
