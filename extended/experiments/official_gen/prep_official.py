"""DSN robustness check: run the OFFICIAL TabSyn and TabDDPM (amazon-science/tabsyn repo, commit cb5ac0f)
on SDN and BCCC, then evaluate our frozen detectors on them exactly like the main TRTS sets.

prep:  python prep_official.py prep  -> tabsyn/data/<name>/<name>.csv, tabsyn/data/Info/<name>.json,
                                       tabsyn/baselines/tabddpm/configs/<name>.toml, meta/<name>.json
post:  python prep_official.py post <name> <method> <sampled.csv>
       -> restores dropped constant columns and the original column names, writes
          gen/<name>/<method>/synthetic.csv in the same layout as our generator outputs.

Input = the same real file our generators were fitted on. Numeric feature columns only (as in our
pipeline); constant columns are removed for fitting and restored afterwards. BCCC is stratified-
subsampled to 150,000 rows (seed 42) because the official models scale with the number of columns
(311 numeric features); SDN uses all rows. The label column is the classification target.
"""
import json, os, sys
import numpy as np, pandas as pd
H = os.path.dirname(os.path.abspath(__file__)); T = H + "/tabsyn"
R = "/path/to/repo/core/"
CFG = {"sdn_off": dict(src=R + "SDN/data/SimplePreprocess_dataset_sdn.csv", label="label", task="binclass", cap=None),
       "bccc_off": dict(src=R + "BCCC/data/BCCC_merged.csv", label="label", task="multiclass", cap=150000,
                        drop=["activity"])}


def prep():
    for name, c in CFG.items():
        df = pd.read_csv(c["src"], low_memory=False)
        df = df.drop(columns=[x for x in c.get("drop", []) if x in df.columns])
        y = df[c["label"]]
        num = [x for x in df.columns if x != c["label"] and pd.api.types.is_numeric_dtype(df[x])]
        X = df[num].replace([np.inf, -np.inf], np.nan)
        const = {x: float(X[x].dropna().iloc[0]) if X[x].notna().any() else 0.0 for x in num if X[x].nunique(dropna=True) <= 1}
        keep = [x for x in num if x not in const]
        out = pd.concat([X[keep].fillna(X[keep].median()), y.astype(str).str.strip()], axis=1)
        if c["cap"] and len(out) > c["cap"]:
            out = out.groupby(c["label"], group_keys=False).apply(
                lambda g: g.sample(max(1, int(round(c["cap"] * len(g) / len(out)))), random_state=42))
        os.makedirs(f"{T}/data/{name}", exist_ok=True)
        out.to_csv(f"{T}/data/{name}/{name}.csv", index=False)
        info = {"name": name, "task_type": c["task"], "header": "infer", "column_names": list(out.columns),
                "num_col_idx": list(range(len(keep))), "cat_col_idx": [], "target_col_idx": [len(keep)],
                "file_type": "csv", "data_path": f"data/{name}/{name}.csv", "test_path": None}
        json.dump(info, open(f"{T}/data/Info/{name}.json", "w"), indent=1)
        os.makedirs(H + "/meta", exist_ok=True)
        json.dump({"kept": keep, "const": const, "label": c["label"], "all_numeric": num, "n_fit_rows": len(out),
                   "class_counts": out[c["label"]].value_counts().to_dict()}, open(f"{H}/meta/{name}.json", "w"), indent=1)
        n_cls = out[c["label"]].nunique()
        toml = open(f"{T}/baselines/tabddpm/configs/adult.toml").read()
        toml = (toml.replace('"configs/adult"', f'"configs/{name}"').replace('"ckpt/adult"', f'"ckpt/{name}"')
                .replace('"sampled/adult"', f'"sampled/{name}"').replace('"Data/adult"', f'"data/{name}"')
                .replace("num_numerical_features = 6", f"num_numerical_features = {len(keep)}")
                .replace('task_type = "binclass"', f'task_type = "{c["task"]}"')
                .replace("num_classes = 2", f"num_classes = {n_cls}")
                .replace("num_samples = 32561", f"num_samples = {2 * len(out)}"))
        open(f"{T}/baselines/tabddpm/configs/{name}.toml", "w").write(toml)
        print(name, "rows", len(out), "features kept", len(keep), "constant dropped", len(const), "classes", n_cls)


def post(name, method, path):
    m = json.load(open(f"{H}/meta/{name}.json"))
    s = pd.read_csv(path)
    for col, v in m["const"].items():
        s[col] = v
    s = s[[c for c in m["all_numeric"] if c in s.columns] + [m["label"]]]
    s[m["label"]] = s[m["label"]].astype(str).str.strip().str.replace(r"\.0$", "", regex=True)
    od = f"{H}/gen/{name}/{method}"; os.makedirs(od, exist_ok=True)
    s.to_csv(f"{od}/synthetic.csv", index=False)
    print(name, method, s.shape, s[m["label"]].value_counts().to_dict())


if __name__ == "__main__":
    prep() if sys.argv[1] == "prep" else post(*sys.argv[2:5])
