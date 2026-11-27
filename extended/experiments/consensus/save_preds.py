"""Run an existing evaluation script unchanged, but also save per-sample predictions.
detector_common.compute_metrics / save_json are wrapped BEFORE the script imports them, so every
metrics_<set>.json written by the script gets a sibling preds_<set>.npz with y_true, y_pred, classes.
Usage: python save_preds.py <script.py> <script args...>"""
import os, sys, runpy, numpy as np
R = "/path/to/repo/core/"
sys.path[:0] = [R + "_shared_detector_src", R + "_shared_split_src"]
import detector_common as dc
_cm, _sj, last = dc.compute_metrics, dc.save_json, {}
def compute_metrics(y_true, y_pred, le):
    last.update(y=np.asarray(y_true), p=np.asarray(y_pred), c=list(le.classes_)); return _cm(y_true, y_pred, le)
def save_json(obj, path):
    b = os.path.basename(path)
    if b.startswith("metrics_") and last:
        np.savez_compressed(os.path.join(os.path.dirname(path), "preds_" + b[8:-5] + ".npz"),
                            y_true=last["y"], y_pred=last["p"], classes=np.array(last["c"]))
    return _sj(obj, path)
dc.compute_metrics, dc.save_json = compute_metrics, save_json
script = sys.argv[1]; sys.argv = [script] + sys.argv[2:]
sys.path.insert(0, os.path.dirname(os.path.abspath(script)))
runpy.run_path(script, run_name="__main__")
