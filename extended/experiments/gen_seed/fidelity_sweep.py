"""W1 / PCD / discriminator AUROC of every evaluation subset of one dataset (main fixed subsets of all
5 generators + the 8 train-budget sweep subsets) against the real data, with the paper's metric code."""
import sys, glob, os, importlib.util, pandas as pd
F = '/path/to/repo/extended/fix_generation/'
sys.path.insert(0, F + 'fidelity')
from metrics import compute_w1, compute_pcd, compute_detection_auroc, _get_numeric_features
from run_verification import load_csv
spec = importlib.util.spec_from_file_location('c', F + 'fidelity/config.py'); c = importlib.util.module_from_spec(spec); spec.loader.exec_module(c)
H = os.path.dirname(os.path.abspath(__file__)); ds = sys.argv[1]
cfg = c.DATASETS[ds]; lab = cfg['label_col'].strip()
real = load_csv(cfg['real'], cfg['label_col'], cfg.get('label_map'))
sets = {f'main_{g}': f'{F}trts_eval_subsets_fixed/{ds}/{g}.csv' for g in ['ctgan', 'tabddpm', 'tabdiff', 'tabsyn', 'tabbyflow']}
sets.update({os.path.basename(p)[:-4]: p for p in sorted(glob.glob(f'{H}/subsets/{ds}/*.csv'))})
rows = []
for name, p in sets.items():
    s = load_csv(p, cfg['label_col'], cfg.get('label_map'))
    f = [x for x in _get_numeric_features(real, lab) if x in s.columns]
    r2, s2 = real[f + [lab]], s[f + [lab]]
    rows.append(dict(dataset=ds, set=name, w1=compute_w1(r2, s2, lab, f), pcd=compute_pcd(r2, s2, f), auroc=compute_detection_auroc(r2, s2, f)))
    print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(f'{H}/results/fidelity_{ds}.csv', index=False)
