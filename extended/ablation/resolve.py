# -*- coding: utf-8 -*-
"""Tiny CLI the sbatch scripts use to turn a SLURM array index into a cell."""
from __future__ import annotations
import sys
import ablation_lib as L


def main():
    cmd = sys.argv[1]
    if cmd == "n_cells":
        print(L.n_cells())
    elif cmd == "train-cell":
        ds, v = L.index_to_cell(int(sys.argv[2]))
        print(f"{ds} {v} {L.output_dir(ds, v)} {L.log_dir(ds, v)}")
    elif cmd == "train-argv":
        ds, v = L.index_to_cell(int(sys.argv[2]))
        print(L.train_cmd_str(ds, v))
    elif cmd == "eval-cell":
        ds, v = L.index_to_cell(int(sys.argv[2]))
        print(f"{ds} {v} {L.eval_dir(ds, v)} {L.log_dir(ds, v)}")
    elif cmd == "matrix":
        for i in range(L.n_cells()):
            ds, v = L.index_to_cell(i)
            print(f"{i:2d}  {ds:12s}  {v}")
    else:
        sys.exit(f"unknown command {cmd!r}")


if __name__ == "__main__":
    main()
