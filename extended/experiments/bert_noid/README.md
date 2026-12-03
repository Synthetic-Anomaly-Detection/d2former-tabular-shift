# DistilBERT and TinySEED on the features shared by all generators

The runs in `../bert_fix/` use every column of the real data, including address and timestamp fields
(`ip.src`, `ip.dst`, `frame.time` for APA-DDoS; `src`, `dst` for SDN; `src_ip`, `dst_ip` for CRCDDoS2022).
Most generators do not produce these fields, so the TRTS scores of those runs mainly reflect missing inputs.

This directory retrains the two language-model detectors on APA-DDoS, SDN, and CRCDDoS2022 with the same
recipe, but restricted to the columns that are present in the outputs of all five generators
(`refs/<dataset>_common_cols.csv`). The only change relative to `../bert_fix/` is the final
`SYNTHETIC_REFERENCE_CSV` line in each `config.py`. Evaluation uses `../bert_fix/eval_driver.py`.

Run: `sbatch run_bert_noid.sbatch` (array tasks 0-5).

Balanced accuracy (single run, seed 42):

| Dataset | Detector | TRTR | CTGAN | TabDDPM | TabDiff | TabSyn | TabbyFlow | Mean TRTS |
|---|---|---|---|---|---|---|---|---|
| APA-DDoS | DistilBERT | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| APA-DDoS | TinySEED | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| SDN | DistilBERT | 0.997 | 0.914 | 0.850 | 0.842 | 0.827 | 0.816 | 0.850 |
| SDN | TinySEED | 0.993 | 0.892 | 0.846 | 0.847 | 0.806 | 0.832 | 0.845 |
| CRCDDoS2022 | DistilBERT | 0.936 | 0.613 | 0.572 | 0.600 | 0.558 | 0.600 | 0.589 |
| CRCDDoS2022 | TinySEED | 0.946 | 0.683 | 0.675 | 0.637 | 0.585 | 0.675 | 0.651 |
