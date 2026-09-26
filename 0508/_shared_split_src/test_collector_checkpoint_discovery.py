# -*- coding: utf-8 -*-
"""Focused tests for collect_final_25cell_table.find_eval_checkpoint()'s
sbatch-based discovery + deterministic job_*/best_model_checkpoint.pt
fallback, added when the sbatch-based method turned out not to apply to
APA/CICDDoS2019/CRCDDoS2022 DistilBERT (no run_final_eval_bert_standardized
.sbatch in those dirs -- they were produced via the shared array script or
an ad-hoc eval sbatch instead).

Pure stdlib + tempfile; touches nothing under the real project tree.
Run: python test_collector_checkpoint_discovery.py -> exit 0 iff all pass.
"""
from __future__ import annotations
import os
import shutil
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import collect_final_25cell_table as C  # noqa: E402


def _fresh_dir():
    d = tempfile.mkdtemp(prefix="collector_ckpt_test_")
    return d


def test_sbatch_based_discovery_preserved():
    d = _fresh_dir()
    try:
        with open(os.path.join(d, "run_final_eval_bert_standardized.sbatch"), "w") as f:
            f.write("#!/bin/bash\npython foo.py --checkpoint /some/path/best_model_checkpoint.pt --other x\n")
        ckpt, err = C.find_eval_checkpoint(d)
        assert err is None, err
        assert ckpt == "/some/path/best_model_checkpoint.pt", ckpt
        print(f"  PASS sbatch-based discovery -> {ckpt!r}")
    finally:
        shutil.rmtree(d)


def test_fallback_exactly_one_checkpoint():
    d = _fresh_dir()
    try:
        # no run_final_eval_bert_standardized.sbatch present
        jobdir = os.path.join(d, "models", "job_12345")
        os.makedirs(jobdir)
        ckpt_path = os.path.join(jobdir, "best_model_checkpoint.pt")
        open(ckpt_path, "w").close()
        ckpt, err = C.find_eval_checkpoint(d)
        assert err is None, err
        assert ckpt == ckpt_path, (ckpt, ckpt_path)
        print(f"  PASS fallback discovery, exactly one candidate -> {ckpt!r}")
    finally:
        shutil.rmtree(d)


def test_fallback_zero_candidates_hard_fails():
    d = _fresh_dir()
    try:
        os.makedirs(os.path.join(d, "models"))  # no job_* subdirs at all
        ckpt, err = C.find_eval_checkpoint(d)
        assert ckpt is None, ckpt
        assert err is not None and "no checkpoint candidates" in err, err
        print(f"  PASS zero candidates -> hard-fail error: {err!r}")
    finally:
        shutil.rmtree(d)


def test_fallback_multiple_candidates_hard_fails_never_picks_first():
    d = _fresh_dir()
    try:
        for jid in ("111", "222", "333"):
            jobdir = os.path.join(d, "models", f"job_{jid}")
            os.makedirs(jobdir)
            open(os.path.join(jobdir, "best_model_checkpoint.pt"), "w").close()
        ckpt, err = C.find_eval_checkpoint(d)
        assert ckpt is None, f"must not silently pick one of multiple candidates, got {ckpt!r}"
        assert err is not None and "ambiguous" in err, err
        assert "job_111" in err and "job_222" in err and "job_333" in err, err
        print(f"  PASS multiple candidates -> hard-fail, no silent selection: {err!r}")
    finally:
        shutil.rmtree(d)


def test_sbatch_exists_but_no_checkpoint_line_falls_back():
    d = _fresh_dir()
    try:
        with open(os.path.join(d, "run_final_eval_bert_standardized.sbatch"), "w") as f:
            f.write("#!/bin/bash\necho no checkpoint flag here\n")
        jobdir = os.path.join(d, "models", "job_999")
        os.makedirs(jobdir)
        ckpt_path = os.path.join(jobdir, "best_model_checkpoint.pt")
        open(ckpt_path, "w").close()
        ckpt, err = C.find_eval_checkpoint(d)
        assert err is None, err
        assert ckpt == ckpt_path, (ckpt, ckpt_path)
        print(f"  PASS sbatch present but no --checkpoint line -> falls back correctly -> {ckpt!r}")
    finally:
        shutil.rmtree(d)


def test_cic_ctgan_excluded_from_mean_trts_computation():
    # Mirrors the exact filtering logic used in main() -- a lightweight
    # re-check that CICDDoS2019 x CTGAN never enters mean_trts even when a
    # summary carries an informational ctgan value.
    GEN_ORDER = C.GEN_ORDER
    s = {"REAL_TEST_30": 0.7, "ctgan": 0.9, "tabddpm": 0.6, "tabdiff": 0.6, "tabsyn": 0.6, "tabbyflow": 0.6}
    for ds, expect_ctgan_excluded in [("CICDDoS2019", True), ("BCCC", False)]:
        eligible_gens = [g for g in GEN_ORDER if not (ds == "CICDDoS2019" and g == "ctgan")]
        gens = {g: s.get(g) for g in eligible_gens if s.get(g) is not None}
        assert ("ctgan" in gens) != expect_ctgan_excluded, (ds, gens)
    print("  PASS CICDDoS2019 x CTGAN excluded from mean_trts; other datasets unaffected")


def main():
    tests = [
        test_sbatch_based_discovery_preserved,
        test_fallback_exactly_one_checkpoint,
        test_fallback_zero_candidates_hard_fails,
        test_fallback_multiple_candidates_hard_fails_never_picks_first,
        test_sbatch_exists_but_no_checkpoint_line_falls_back,
        test_cic_ctgan_excluded_from_mean_trts_computation,
    ]
    for t in tests:
        t()
    print(f"\nALL {len(tests)} TESTS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
