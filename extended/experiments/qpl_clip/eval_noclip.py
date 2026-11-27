"""② QPL clipping ablation, test-time.

Runs the unchanged standardized D2Former evaluation, but with the QPL tokenizer's out-of-range
clipping removed: values below the first training boundary extrapolate linearly in the first
interval (component < 0) and values above the last boundary extrapolate in the last interval
(component > 1). Interior intervals are encoded exactly as before. Also writes, per evaluated set,
the share of feature values that fall outside the real-training [min, max] (how often clipping fires).
Usage: same arguments as final_eval_ft_transformer_standardized.py
"""
import os, sys, json
R = "/path/to/repo/0508/"
sys.path[:0] = [R + "_shared_detector_src", R + "_shared_split_src"]
import torch
import final_eval_ft_transformer as base

_orig_forward = base.QPLFeatureTokenizer.forward
STATS = {"n_values": 0, "n_below": 0, "n_above": 0}


def forward_noclip(self, x):
    if self.training:
        x = self.feat_drop(x)
    L = self.boundaries[:, :-1].unsqueeze(0); Rb = self.boundaries[:, 1:].unsqueeze(0)
    xe = x.unsqueeze(-1)
    below = (Rb <= xe).float()
    in_bin = ((xe >= L) & (xe < Rb)).float()
    width = (Rb - L).clamp(min=1e-8)
    frac = ((xe - L) / width).clamp(0., 1.)
    v = below + in_bin * frac
    lo, hi = self.boundaries[:, 0].unsqueeze(0), self.boundaries[:, -1].unsqueeze(0)   # [1, F]
    under, over = x < lo, x >= hi
    STATS["n_values"] += x.numel(); STATS["n_below"] += int(under.sum()); STATS["n_above"] += int(over.sum())
    # first interval: linear extrapolation below the lowest boundary (all higher intervals stay 0)
    v0 = (x - L[..., 0]) / width[..., 0]
    v[..., 0] = torch.where(under, v0, v[..., 0])
    # last interval: linear extrapolation above the highest boundary (all lower intervals stay 1)
    vl = (x - L[..., -1]) / width[..., -1]
    v[..., -1] = torch.where(over, vl, v[..., -1])
    tokens = torch.einsum('bft,ftd->bfd', v, self.W) + self.b.unsqueeze(0)
    return self.norm(tokens)


base.QPLFeatureTokenizer.forward = forward_noclip
import final_eval_ft_transformer_standardized as std  # noqa: E402

if __name__ == "__main__":
    out = sys.argv[sys.argv.index("--output") + 1]
    std.main()
    os.makedirs(out, exist_ok=True)
    json.dump(STATS, open(os.path.join(out, "out_of_range_stats_all_sets.json"), "w"), indent=1)
