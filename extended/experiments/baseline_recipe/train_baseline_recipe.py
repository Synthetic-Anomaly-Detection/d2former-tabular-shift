"""Baseline-fairness control: train the standardized MLP / TabTransformer with D2Former's
EXACT training recipe (loss, class weights, per-class caps + re-shuffled oversampling, MixUp,
optimizer settings, schedule, epochs/patience, val-BA checkpoint selection).

Unchanged vs. the standardized baselines: preprocessing (preprocess_train_from_manifest), split
manifests, model architecture (train_mlp.MLP / train_tabtransformer.TabTransformer with the standardized
defaults), saved artefact format (so final_eval_{mlp,tabtransformer}_standardized.py evaluate it as-is).
The recipe arguments are parsed from <DS>/Detector/FT-Transformer/run_train_ft_transformer_standardized.sbatch.
"""
import argparse, os, re, sys, json
import numpy as np, torch, joblib
R = "/path/to/repo/core/"
sys.path[:0] = [R + "_shared_detector_src", R + "_shared_split_src"]
from detector_common import preprocess_train_from_manifest, compute_metrics, save_json, set_seed
from split_manifest import load_canonical, load_manifest_ids
from train_ft_transformer import train_ft_model
from train_mlp import MLP
from train_tabtransformer import TabTransformer

RECIPE_KEYS = ["epochs", "patience", "batch_size", "lr", "weight_decay", "focal_gamma", "loss_type", "loss_alpha",
               "class_recall_weights", "per_class_caps", "mixup_alpha", "label_smoothing", "lr_schedule"]
RECIPE_FLAGS = ["oversample_minority", "oversample_reshuffle"]


def recipe(ds):
    s = open(f"{R}{ds}/Detector/FT-Transformer/run_train_ft_transformer_standardized.sbatch").read()
    a = {k: v.strip('"\'') for k, v in re.findall(r"--([a-z_]+)[ =]([^\s\\]+)", s)}
    r = {k: a[k] for k in RECIPE_KEYS if k in a}
    for f in RECIPE_FLAGS:
        r[f] = bool(re.search(rf"--{f}\b", s))
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["mlp", "tabtransformer"], required=True)
    ap.add_argument("--dataset", required=True); ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--output", required=True); ap.add_argument("--max_train_rows", type=int, default=None)
    a = ap.parse_args(); os.makedirs(a.output, exist_ok=True); set_seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    rc = recipe(a.dataset); print("recipe:", rc, flush=True)
    real = load_canonical(a.dataset)
    tr, va, te = (load_manifest_ids(a.dataset, s) for s in ("train", "val", "test"))
    if a.max_train_rows and len(tr) > a.max_train_rows:  # same cap as the standardized baselines on CIC
        tr = np.sort(np.random.default_rng(a.seed).choice(tr, a.max_train_rows, replace=False))
    Xtr, ytr, Xva, yva, Xte, yte, le, scaler, feats, meta = preprocess_train_from_manifest(real, tr, va, test_row_ids=te)
    nc = len(le.classes_)
    model = MLP(Xtr.shape[1], nc) if a.model == "mlp" else TabTransformer(Xtr.shape[1], nc, d_model=128, n_heads=8, n_layers=4, d_ff=256)
    model = model.to(dev)
    flt = lambda k: [float(x) for x in rc[k].split(",")] if k in rc else None
    caps = [int(float(x)) for x in rc["per_class_caps"].split(",")] if "per_class_caps" in rc else None
    model, hist = train_ft_model(
        model, Xtr, ytr, seed=a.seed, batch_size=int(rc["batch_size"]), max_epochs=int(rc["epochs"]),
        patience=int(rc["patience"]), lr=float(rc["lr"]), weight_decay=float(rc["weight_decay"]), device=dev,
        focal_gamma=float(rc.get("focal_gamma", 0)), label_smoothing=float(rc.get("label_smoothing", 0)),
        mixup_alpha=float(rc.get("mixup_alpha", 0)), X_val_external=Xva, y_val_external=yva,
        lr_schedule=rc.get("lr_schedule", "constant"), checkpoint_dir=a.output, loss_type=rc.get("loss_type", "focal"),
        oversample_minority=rc["oversample_minority"], loss_alpha=float(rc.get("loss_alpha", 0.7)),
        per_class_caps=caps, oversample_reshuffle=rc["oversample_reshuffle"],
        class_recall_weights=flt("class_recall_weights"))
    model.eval()
    with torch.no_grad():
        pred = torch.cat([model(torch.tensor(Xte[i:i + 4096], dtype=torch.float32, device=dev)).argmax(1).cpu()
                          for i in range(0, len(Xte), 4096)]).numpy()
    m = compute_metrics(yte, pred, le); m["classes"] = list(le.classes_)
    torch.save(model.state_dict(), os.path.join(a.output, "model_best.pt"))
    joblib.dump(scaler, os.path.join(a.output, "scaler.pkl")); joblib.dump(feats, os.path.join(a.output, "feature_names.pkl"))
    joblib.dump(list(le.classes_), os.path.join(a.output, "classes.pkl"))
    save_json(m, os.path.join(a.output, "metrics_real_test.json"))
    meta_out = {"model_type": a.model, "protocol": "standardized_v1+d2former_recipe", "recipe": rc, "seed": a.seed,
                "best_artifact": "model_best.pt"}
    if a.model == "tabtransformer":  # final_eval_tabtransformer_standardized.py rebuilds the model from these keys
        meta_out.update(d_model=128, n_heads=8, n_layers=4, d_ff=256)
    save_json(meta_out, os.path.join(a.output, "model_meta.json"))
    print("real test BA", m["balanced_accuracy"], flush=True)


if __name__ == "__main__":
    main()
