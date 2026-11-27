# -*- coding: utf-8 -*-
"""Ablation smoke tests. Runs in a short GPU/CPU SLURM job. Creates only
throw-away artefacts under extended/ablation/_smoke/. Exit 0 iff
every check passes.

Covers proposal section 8 (#1-#14) plus the user's additional required tests.
No production file is modified; train_ft_transformer.py is imported as a module.
"""
from __future__ import annotations
import json
import os
import shutil
import sys
import tempfile
import traceback

import numpy as np

import ablation_lib as L

sys.path.insert(0, L.SHARED_SRC)
sys.path.insert(0, L.SPLIT_SRC)

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import joblib  # noqa: E402
from sklearn.metrics import balanced_accuracy_score  # noqa: E402

import train_ft_transformer as TFT  # noqa: E402
from detector_common import preprocess_train_from_manifest, set_seed  # noqa: E402
from split_manifest import load_canonical, load_manifest_ids  # noqa: E402

SMOKE_DIR = os.path.join(L.ABL_ROOT, "_smoke")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
RESULTS = []


def check(name, cond, detail=""):
    ok = bool(cond)
    RESULTS.append((name, ok, detail))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  -- {detail}" if detail else ""))
    return ok


def build(variant, n_feat, n_classes):
    m = TFT.FTTransformer(
        n_feat, n_classes,
        d_model=512, n_heads=8, n_layers=8, d_ff=1024, dropout=0.15,
        use_feat_norm=L.VARIANT_SPEC[variant]["meta"]["use_feat_norm"],
        feat_dropout=0.0, use_proto=False,
        use_pooled_head=L.VARIANT_SPEC[variant]["meta"]["use_pooled_head"],
        pool_type="stats",
        tokenizer=L.VARIANT_SPEC[variant]["meta"]["tokenizer"],
        n_qpl_bins=128,
    )
    return m


def main() -> int:
    if os.path.isdir(SMOKE_DIR):
        shutil.rmtree(SMOKE_DIR)
    os.makedirs(SMOKE_DIR, exist_ok=True)
    print(f"device={DEVICE}")

    # ---- data: small real APA slice via the manifest pipeline ----
    print("\n[data] loading APA canonical + manifest val/train slice ...")
    real_df = load_canonical("APA")
    _rng = np.random.RandomState(0)
    tr_ids = load_manifest_ids("APA", "train")
    va_ids = load_manifest_ids("APA", "val")
    te_ids = load_manifest_ids("APA", "test")
    tr_ids = _rng.choice(tr_ids, min(15000, len(tr_ids)), replace=False)
    va_ids = _rng.choice(va_ids, min(4000, len(va_ids)), replace=False)
    Xtr, ytr, Xva, yva, Xte, yte, le, scaler, feats, meta = preprocess_train_from_manifest(
        real_df, tr_ids, va_ids, label_col_override=None, test_row_ids=te_ids[:1000])
    n_feat, n_classes = Xtr.shape[1], int(max(ytr) + 1)
    print(f"[data] n_feat={n_feat} n_classes={n_classes} Xtr={Xtr.shape} Xva={Xva.shape}")

    VARIANTS6 = L.NEW_VARIANTS[:3] + L.NEW_VARIANTS[3:]  # all 5 new + we add full below
    ALL6 = ["base_transformer", "qpl_only", "stats_only", "full_d2former",
            "featnorm_ctrl_cls_only", "featnorm_ctrl_stats"]

    xb = torch.tensor(Xva[:16], dtype=torch.float32, device=DEVICE)

    # ================= #1-#9 : forward pass / shapes / dims / finite =========
    print("\n[#1-#9] forward pass, token count, representation dims, logit shape, finiteness")
    for v in ALL6:
        set_seed(0)
        m = build(v, n_feat, n_classes).to(DEVICE).eval()
        spec = L.VARIANT_SPEC[v]
        pooled = spec["meta"]["use_pooled_head"]

        # token count: encoder sees F+1
        tok = m.tokenizer(xb)
        check(f"{v}: tokenizer emits F tokens", tok.shape[1] == n_feat, f"{tuple(tok.shape)}")
        with torch.no_grad():
            logits = m(xb)
        check(f"{v}: logit shape (B,C)", tuple(logits.shape) == (16, n_classes), f"{tuple(logits.shape)}")
        check(f"{v}: outputs finite (no NaN/Inf)", torch.isfinite(logits).all().item())

        if pooled:
            check(f"{v}: statistical repr before fusion == 4d=2048",
                  m.fusion[1].in_features == L.STAT_REPR_DIM, f"{m.fusion[1].in_features}")
            check(f"{v}: fused vector dim == d=512",
                  m.fusion[1].out_features == L.FUSED_REPR_DIM, f"{m.fusion[1].out_features}")
        check(f"{v}: classifier-head input dim == d=512",
              m.head[1].in_features == L.HEAD_INPUT_DIM, f"{m.head[1].in_features}")

    # ================= #5 explicit: encoder input seq len = F+1 =============
    print("\n[#5] encoder input sequence length == F + 1")
    m = build("full_d2former", n_feat, n_classes).to(DEVICE).eval()
    captured = {}
    h = m.encoder.register_forward_pre_hook(lambda mod, inp: captured.__setitem__("L", inp[0].shape[1]))
    with torch.no_grad():
        m(xb)
    h.remove()
    check("encoder sees F+1 tokens", captured.get("L") == n_feat + 1, f"{captured.get('L')} vs {n_feat + 1}")

    # ================= #6 : CLS excluded from mean/max/std ==================
    print("\n[#6] CLS token excluded from mean / max / std pooling")
    pool = TFT.TokenStatsPool()
    t0 = torch.randn(4, n_feat + 1, 512)
    base = pool(t0.clone())
    t1 = t0.clone(); t1[:, 0, :] = 1e9          # blow up CLS only
    withcls = pool(t1)
    check("TokenStatsPool ignores index 0 (CLS)", torch.allclose(base, withcls, atol=1e-4)
          and torch.isfinite(withcls).all().item())
    check("TokenStatsPool output dim == 3d", base.shape[-1] == 3 * 512, f"{base.shape[-1]}")

    # ================= #7 : representation dims d vs 4d ====================
    print("\n[#7] representation dimensions")
    check("CLS-only variant feeds head R^d (512)",
          build("base_transformer", n_feat, n_classes).head[1].in_features == 512)
    mp = build("stats_only", n_feat, n_classes)
    check("stats variant: concat R^4d(2048) -> fuse R^d(512) -> head R^d(512)",
          mp.fusion[1].in_features == 2048 and mp.fusion[1].out_features == 512
          and mp.head[1].in_features == 512)

    # ================= #8 : logit shape for every dataset's #classes ========
    print("\n[#8] logit shape for each dataset's class count")
    for ds in L.DATASETS:
        c = L.DATASET_CFG[ds]["n_classes"]
        mm = build("full_d2former", 12, c).to(DEVICE).eval()
        with torch.no_grad():
            lg = mm(torch.randn(8, 12, device=DEVICE))
        check(f"{ds}: logits (8,{c})", tuple(lg.shape) == (8, c), f"{tuple(lg.shape)}")

    # ================= #10 : backprop reaches every sub-module ==============
    print("\n[#10] backprop reaches tokenizer / encoder / pooling+fusion / head")
    for v in ["base_transformer", "full_d2former"]:
        set_seed(0)
        m = build(v, n_feat, n_classes).to(DEVICE).train()
        yb = torch.tensor(yva[:16], dtype=torch.long, device=DEVICE)
        m.zero_grad()
        loss = nn.functional.cross_entropy(m(xb), yb)
        loss.backward()
        gmap = {n: (p.grad is not None and torch.isfinite(p.grad).all().item()
                    and p.grad.abs().sum().item() > 0)
                for n, p in m.named_parameters()}
        check(f"{v}: tokenizer grads flow", any(gmap[n] for n in gmap if n.startswith("tokenizer")))
        check(f"{v}: encoder grads flow", any(gmap[n] for n in gmap if n.startswith("encoder")))
        check(f"{v}: head grads flow", any(gmap[n] for n in gmap if n.startswith("head")))
        if L.VARIANT_SPEC[v]["meta"]["use_pooled_head"]:
            check(f"{v}: fusion grads flow", any(gmap[n] for n in gmap if n.startswith("fusion")))

    # ================= #11 : fixed-seed eval forward passes identical =======
    print("\n[#11] eval-mode repeated forward passes bitwise identical")
    for v in ALL6:
        set_seed(0)
        m = build(v, n_feat, n_classes).to(DEVICE).eval()
        with torch.no_grad():
            a = m(xb); b = m(xb)
        check(f"{v}: eval forward deterministic", torch.equal(a, b))

    # ================= #12 : small training run -> decreasing loss =========
    print("\n[#12] short training smoke: loss decreases")
    set_seed(0)
    m = build("full_d2former", n_feat, n_classes).to(DEVICE).train()
    if m.tokenizer.__class__.__name__ == "QPLFeatureTokenizer":
        m.tokenizer.set_boundaries(Xtr.astype(np.float32))
        m.tokenizer.boundaries = m.tokenizer.boundaries.to(DEVICE)
    opt = torch.optim.AdamW(m.parameters(), lr=2e-4)
    # balanced 600-row batch
    per = [np.where(ytr == c)[0] for c in range(n_classes)]
    assert all(len(p) > 0 for p in per), f"missing class in smoke train slice: {[len(p) for p in per]}"
    k = min(200, min(len(p) for p in per))
    idx = np.concatenate([np.random.RandomState(0).choice(p, k) for p in per])
    bx = torch.tensor(Xtr[idx], dtype=torch.float32, device=DEVICE)
    by = torch.tensor(ytr[idx], dtype=torch.long, device=DEVICE)
    losses = []
    for step in range(80):
        opt.zero_grad()
        ls = nn.functional.cross_entropy(m(bx), by)
        ls.backward(); opt.step()
        losses.append(ls.item())
    check("training loss finite throughout", all(np.isfinite(losses)))
    check("training loss decreased >= 30%", losses[-1] < 0.7 * losses[0],
          f"{losses[0]:.4f} -> {losses[-1]:.4f}")

    # ================= #13 : tag_variant_meta writes required keys =========
    print("\n[#13] checkpoint metadata records variant/tokenizer/pooling/seed/manifest/selection-metric")
    # static contract check on tag_variant_meta.py's written schema
    src = open(os.path.join(L.ABL_ROOT, "tag_variant_meta.py")).read()
    need = ["variant_name", "ablation_factor_tokenizer", "ablation_factor_pooling",
            "feat_norm_effective", "best_epoch", "best_val_balanced_accuracy",
            "best_epoch_selection_rule", "seed", "manifest_dataset",
            "statistical_representation_dim", "fused_representation_dim",
            "classifier_head_input_dim", "retained_feature_list_sha256"]
    check("tag_variant_meta writes all required keys", all(k in src for k in need),
          f"missing={[k for k in need if k not in src]}")

    # ================= #14 : eval guard rejects incompatible checkpoints ====
    print("\n[#14] evaluation refuses failed / incomplete / metadata-incompatible runs")
    import ablation_eval_guard as G
    fake = os.path.join(SMOKE_DIR, "stats_only", "APA")
    fake_ev = os.path.join(SMOKE_DIR, "stats_only", "APA_eval")
    os.makedirs(fake, exist_ok=True)
    _od, _ed = G.L.output_dir, G.L.eval_dir
    G.L.output_dir = lambda ds, v: fake
    G.L.eval_dir = lambda ds, v: fake_ev
    good_meta = dict(L.VARIANT_SPEC["stats_only"]["meta"])
    good_meta.update({"model_type": "ft_transformer_v3", "n_classes": 3, "d_model": 512,
                      "n_heads": 8, "n_layers": 8, "d_ff": 1024, "feat_dropout": 0.0,
                      "use_proto": False, "use_intersample_attn": False, "use_daft_gate": False,
                      "training_complete": True, "ablation_tagged": True,
                      "selection_metric": "val_balanced_accuracy", "split_source": "manifest",
                      "variant_name": "stats_only", "feat_norm_effective": "active"})
    for art in ["model_best.pt", "scaler.pkl", "feature_names.pkl", "classes.pkl", "thresholds.npy"]:
        open(os.path.join(fake, art), "wb").close()

    import io
    import contextlib

    def run_guard(m):
        with open(os.path.join(fake, "model_meta.json"), "w") as f:
            json.dump(m, f)
        argv_bak = sys.argv
        sys.argv = ["g", "APA", "stats_only"]
        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf):
                rc = G.main()
        except SystemExit as e:
            rc = e.code
        except Exception as e:  # noqa: BLE001
            rc = 99
            buf.write(f"EXC {e}")
        finally:
            sys.argv = argv_bak
        return rc, buf.getvalue()

    bad_incomplete = dict(good_meta); bad_incomplete["training_complete"] = False
    bad_untagged = dict(good_meta); bad_untagged.pop("ablation_tagged")
    bad_tok = dict(good_meta); bad_tok["tokenizer"] = "qpl"
    bad_pool = dict(good_meta); bad_pool["use_pooled_head"] = False
    bad_sel = dict(good_meta); bad_sel["selection_metric"] = "val_loss"
    bad_variant = dict(good_meta); bad_variant["variant_name"] = "full_d2former"
    for label, m, reason in [
        ("incomplete run", bad_incomplete, "training_complete"),
        ("untagged run", bad_untagged, "ablation_tagged"),
        ("tokenizer mismatch", bad_tok, "tokenizer"),
        ("pooling mismatch", bad_pool, "use_pooled_head"),
        ("non-val-BA selection metric", bad_sel, "selection_metric"),
        ("variant_name mismatch", bad_variant, "variant_name"),
    ]:
        rc, out = run_guard(m)
        check(f"guard rejects {label}", rc == 1 and reason in out, f"rc={rc}")
    # a metadata-clean tagged meta passes the metadata gate; it then fails ONLY
    # on the deliberately-empty stub checkpoint, not on any metadata rule:
    rc, out = run_guard(good_meta)
    meta_words = ["training_complete !=", "ablation_tagged !=", "!= spec",
                  "selection_metric=", "variant_name="]
    check("guard's metadata gate accepts a clean tagged meta",
          not any(w in out for w in meta_words),
          "unexpected metadata rejection" if any(w in out for w in meta_words) else "")
    G.L.output_dir, G.L.eval_dir = _od, _ed  # restore

    # ================= extra: FeatureNorm effective behaviour ==============
    print("\n[extra] FeatureNorm records flag + resolved effective behaviour")
    for v, want_mod, want_eff in [
        ("base_transformer", "FeatureNorm", "active"),
        ("stats_only", "FeatureNorm", "active"),
        ("qpl_only", "none", "bypassed_by_qpl_tokenizer"),
        ("full_d2former", "none", "bypassed_by_qpl_tokenizer"),
        ("featnorm_ctrl_cls_only", "Identity", "disabled_by_flag"),
        ("featnorm_ctrl_stats", "Identity", "disabled_by_flag"),
    ]:
        m = build(v, n_feat, n_classes)
        tk = m.tokenizer
        if isinstance(tk, TFT.QPLFeatureTokenizer):
            mod = "none"
        else:
            mod = type(getattr(tk, "feat_norm", None)).__name__
            mod = {"NoneType": "none"}.get(mod, mod)
        check(f"{v}: FeatureNorm module == {want_mod}", mod == want_mod, f"got {mod}")
        check(f"{v}: spec feat_norm_effective == {want_eff}",
              L.VARIANT_SPEC[v]["feat_norm_effective"] == want_eff)

    # QPL metadata explicitly states FeatureNorm bypass
    check("qpl variants' spec explicitly states FeatureNorm bypass",
          L.VARIANT_SPEC["qpl_only"]["feat_norm_effective"] == "bypassed_by_qpl_tokenizer"
          and L.VARIANT_SPEC["full_d2former"]["feat_norm_effective"] == "bypassed_by_qpl_tokenizer")

    # standard --no_feat_norm variants actually bypass FeatureNorm
    for v in ["featnorm_ctrl_cls_only", "featnorm_ctrl_stats"]:
        m = build(v, n_feat, n_classes).eval()
        x = torch.randn(4, n_feat)
        # Identity feat_norm => tokenizer output equals the no-feat-norm math path
        check(f"{v}: FeatureNorm is nn.Identity (bypassed)",
              isinstance(m.tokenizer.feat_norm, nn.Identity))

    # ================= extra: same retained feature list ===================
    print("\n[extra] retained feature list identical across variants within a dataset")
    # feature selection happens in main() BEFORE model construction and is
    # tokenizer/pool independent; tag_variant_meta.py enforces equality vs the
    # reused full_d2former list. Confirm the reference list exists for all 5.
    for ds in L.DATASETS:
        fp = os.path.join(L.existing_full_output_dir(ds), "feature_names.pkl")
        check(f"{ds}: reference feature_names.pkl present", os.path.exists(fp),
              f"{len(joblib.load(fp))} features" if os.path.exists(fp) else "MISSING")
    check("tag_variant_meta enforces feature-list identity vs full_d2former",
          "retained feature list differs from full_d2former" in
          open(os.path.join(L.ABL_ROOT, "tag_variant_meta.py")).read())

    # ================= extra: selection metric is val BA, not val loss =====
    print("\n[extra] best-checkpoint selection uses validation balanced accuracy")
    tsrc = open(L.TRAIN_SCRIPT).read()
    check("train loop monitors (1 - val_balanced_accuracy), not a CE/focal val loss",
          "vl = 1.0 - _val_ba" in tsrc and "_val_ba = balanced_accuracy_score" in tsrc)
    for ds in L.DATASETS:
        mp = os.path.join(L.existing_full_output_dir(ds), "model_meta.json")
        sm = json.load(open(mp)).get("selection_metric")
        check(f"{ds}: committed full meta selection_metric == val_balanced_accuracy",
              sm == "val_balanced_accuracy", f"got {sm!r}")
    check("tag_variant_meta FAILS on non-val-BA selection metric",
          "checkpoint was NOT selected by validation balanced accuracy" in src)

    # ================= extra: no output path overlaps existing results =====
    print("\n[extra] no ablation output path overlaps an existing standardized result")
    abl_real = os.path.realpath(L.ABL_ROOT)
    overlaps = []
    for ds in L.DATASETS:
        for p in (L.existing_full_output_dir(ds), L.existing_full_eval_dir(ds)):
            pr = os.path.realpath(p)
            if pr.startswith(abl_real + os.sep) or abl_real.startswith(pr + os.sep):
                overlaps.append(p)
    check("ablation root disjoint from existing standardized result trees", not overlaps, str(overlaps))
    for ds in L.DATASETS:
        for v in L.NEW_VARIANTS:
            od = os.path.realpath(L.output_dir(ds, v))
            ed = os.path.realpath(L.eval_dir(ds, v))
            bad = any(od == os.path.realpath(L.existing_full_output_dir(x)) or
                      ed == os.path.realpath(L.existing_full_eval_dir(x)) for x in L.DATASETS)
            if bad:
                overlaps.append((ds, v))
    check("every ablation cell path is unique vs existing results", not overlaps)

    # ---- summary ----
    shutil.rmtree(SMOKE_DIR, ignore_errors=True)
    n_pass = sum(1 for _, ok, _ in RESULTS if ok)
    n_fail = len(RESULTS) - n_pass
    print(f"\n================  SMOKE SUMMARY: {n_pass}/{len(RESULTS)} passed, {n_fail} failed  ================")
    if n_fail:
        for nm, ok, det in RESULTS:
            if not ok:
                print(f"  FAIL: {nm}  {det}")
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        traceback.print_exc()
        sys.exit(1)
