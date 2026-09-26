from __future__ import annotations

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bert_text_detector import cli_final_eval

if __name__ == "__main__":
    cli_final_eval()
