"""
Dataset and generator path configuration for generation_verification.

Real data paths point to the original CSVs used for generator training
(string class labels, matching the synthetic perclass CSVs).
"""

from pathlib import Path
from typing import Dict, Any

ROOT = Path(__file__).parent.parent  # → core/

DATASETS: Dict[str, Any] = {

    "APA": {
        "real":      ROOT / "APA/data/APA-DDoS-Dataset.csv",
        "label_col": "Label",
        "generators": {
            "CTGAN":     ROOT / "APA/Generator/CTGAN/output_perclass/synthetic_apa_ctgan_perclass.csv",
            "TabDDPM":   ROOT / "APA/Generator/TabDDPM/output_perclass/synthetic_apa_tabddpm_perclass.csv",
            "TabDiff":   ROOT / "APA/Generator/TabDiff/output_perclass/synthetic_apa_tabdiff_perclass.csv",
            "TabSyn":    ROOT / "APA/Generator/TabSyn/output_perclass/synthetic_apa_tabsyn_perclass.csv",
            "TabbyFlow": ROOT / "APA/Generator/TabbyFlow-OT/output_perclass/synthetic_apa_tabbyflow_perclass.csv",
        },
    },

    "SDN": {
        "real":      ROOT / "SDN/data/dataset_sdn.csv",
        "label_col": "label",
        "generators": {
            "CTGAN":     ROOT / "SDN/Generator/CTGAN/output_perclass/synthetic_sdn_ctgan_perclass.csv",
            "TabDDPM":   ROOT / "SDN/Generator/TabDDPM/output_perclass/synthetic_sdn_tabddpm_perclass.csv",
            "TabDiff":   ROOT / "SDN/Generator/TabDiff/output_perclass/synthetic_sdn_tabdiff_perclass.csv",
            "TabSyn":    ROOT / "SDN/Generator/TabSyn/output_perclass/synthetic_sdn_tabsyn_perclass.csv",
            "TabbyFlow": ROOT / "SDN/Generator/TabbyFlow-OT/output_perclass/synthetic_sdn_tabbyflow_perclass.csv",
        },
    },

    "BCCC": {
        "real":      ROOT / "BCCC/data/BCCC_merged_iat_fixed_clean.csv",
        "label_col": "label",
        "generators": {
            "CTGAN":     ROOT / "BCCC/Generator/CTGAN/output_ctgan_perclass/synthetic_bccc_ctgan_perclass.csv",
            "TabDDPM":   ROOT / "BCCC/Generator/TabDDPM/output_tabddpm_perclass/synthetic_bccc_tabddpm_perclass.csv",
            "TabDiff":   ROOT / "BCCC/Generator/TabDiff/output_tabdiff_perclass/synthetic_bccc_tabdiff_perclass.csv",
            "TabSyn":    ROOT / "BCCC/Generator/TabSyn/output_tabsyn_perclass/synthetic_bccc_tabsyn_perclass.csv",
            "TabbyFlow": ROOT / "BCCC/Generator/TabbyFlow-OT/output_tabbyflow_perclass/synthetic_bccc_tabbyflow_perclass.csv",
        },
    },

    "CICDDoS2019": {
        "real":      ROOT / "CICDDoS2019/data/CICDDoS2019_stratified_real.csv",
        "label_col": "Label",
        "generators": {
            "CTGAN":     ROOT / "CICDDoS2019/Generator/CTGAN/output_perclass/synthetic_cic_ctgan_perclass.csv",
            "TabDDPM":   ROOT / "CICDDoS2019/Generator/TabDDPM/output_perclass/synthetic_cic_tabddpm_perclass.csv",
            "TabDiff":   ROOT / "CICDDoS2019/Generator/TabDiff/output_perclass/synthetic_cic_tabdiff_perclass.csv",
            "TabSyn":    ROOT / "CICDDoS2019/Generator/TabSyn/output_perclass/synthetic_cic_tabsyn_perclass.csv",
            "TabbyFlow": ROOT / "CICDDoS2019/Generator/TabbyFlow-OT/output_perclass/synthetic_cic_tabbyflow_perclass.csv",
        },
    },

    "CRCDDoS2022": {
        "real":      ROOT / "CRCDDoS2022/data/SimplePreprocess_DAY3.csv",
        "label_col": "label",
        # Real data stores int-coded labels (see data/create_simple_preprocess_crc.py:
        # LABEL_MAP = {"Normal": 0, "DDos Attack": 1}) while every synthetic CSV stores
        # the original string labels. Map codes -> canonical strings (both int and str
        # key forms, since a value may arrive as either after CSV round-tripping) so
        # real and synthetic labels compare on the same footing.
        "label_map": {0: "Normal", 1: "DDos Attack", "0": "Normal", "1": "DDos Attack"},
        "generators": {
            "CTGAN":     ROOT / "CRCDDoS2022/Generator/CTGAN/output_perclass/synthetic_crc_ctgan_perclass.csv",
            "TabDDPM":   ROOT / "CRCDDoS2022/Generator/TabDDPM/output_perclass/synthetic_crc_tabddpm_perclass.csv",
            "TabDiff":   ROOT / "CRCDDoS2022/Generator/TabDiff/output_perclass/synthetic_crc_tabdiff_perclass.csv",
            "TabSyn":    ROOT / "CRCDDoS2022/Generator/TabSyn/output_perclass/synthetic_crc_tabsyn_perclass.csv",
            "TabbyFlow": ROOT / "CRCDDoS2022/Generator/TabbyFlow-OT/output_perclass/synthetic_crc_tabbyflow_perclass.csv",
        },
    },

}
