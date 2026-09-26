from __future__ import annotations

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bert_text_detector import cli_train

if __name__ == "__main__":
    cli_train(default_model_name_or_path="huawei-noah/TinyBERT_General_4L_312D")
