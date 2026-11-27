import torch
import torch.nn as nn
from transformers import AutoModel

class SE_TransformerHidden(nn.Module):
    def __init__(self, d_model, r, dropout, activation):
        super().__init__()
        act = nn.ReLU(inplace=True) if activation.lower()=="relu" else nn.GELU()
        hid = max(d_model // r, 1)
        self.fc = nn.Sequential(
            nn.Linear(d_model, hid), act, nn.Dropout(dropout),
            nn.Linear(hid, d_model), nn.Sigmoid()
        )

    def forward(self, H, attention_mask=None):  # H: (B,L,D)
        if attention_mask is None:
            z = H.mean(dim=1)                                   # (B,D)
        else:
            m = attention_mask.unsqueeze(-1).float()            # (B,L,1)
            z = (H * m).sum(dim=1) / m.sum(dim=1).clamp_min(1e-6)
        g = self.fc(z).unsqueeze(1)                             # (B,1,D)
        return H * g

class DistilBertSEForDDOS(nn.Module):
    def __init__(self, name, num_labels, r, dropout, activation,
                 n_features=0, ifa_n_heads=4, ifa_dropout=0.1, max_seq_len=None):
        # n_features/ifa_n_heads/ifa_dropout/max_seq_len: accepted ONLY for
        # call-site compatibility with the shared standardized eval driver
        # (run_bert_synthetic_eval_standardized.py), which instantiates
        # every model with this signature. This is the UNMODIFIED original
        # architecture -- it has no IFA and needs no positional-embedding
        # expansion (MAX_SEQ_LEN=512 fits natively) -- so these are no-ops.
        # Fail loudly rather than silently ignore a real request for either.
        assert not n_features, (
            "DistilBertSEForDDOS (original architecture) does not support IFA; "
            f"got n_features={n_features}. This checkpoint/config combination "
            "is not for the unmodified original model."
        )
        super().__init__()
        self.backbone = AutoModel.from_pretrained(name)   # DistilBertModel
        d = self.backbone.config.hidden_size
        if max_seq_len is not None:
            native = getattr(self.backbone.config, "max_position_embeddings", 512)
            assert max_seq_len <= native, (
                f"DistilBertSEForDDOS (original architecture) has no positional-"
                f"embedding expansion; requested max_seq_len={max_seq_len} exceeds "
                f"the backbone's native {native}."
            )
        self.se = SE_TransformerHidden(d, r=r, dropout=dropout, activation=activation)
        self.dropout = nn.Dropout(dropout)
        self.cls = nn.Linear(d, num_labels)

    def forward(self, input_ids=None, attention_mask=None,
                lower_ids=None, upper_ids=None, alphas=None, **kw):
        # Compatibility shim ONLY: the standardized dataloader's calling
        # convention is (lower_ids, upper_ids, alphas, attention_mask) to
        # support RMT soft-interpolation on other datasets. BCCC's tokenizer
        # never engages RMT (lower_ids == upper_ids == input_ids, alphas ==
        # 0 always -- verified in preprocess_tokenize.py). This model is the
        # UNMODIFIED original DDoSBERT/TinyBERT architecture (byte-identical
        # to the TinySEED-lab redeploy, see se_distilbert.py provenance in
        # the accompanying PROVENANCE file) and never performs soft
        # interpolation itself -- it only ever consumes plain input_ids.
        # The assertions below fail loudly rather than silently computing a
        # wrong result if this file is ever pointed at a dataset where RMT
        # is actually active.
        if lower_ids is not None:
            assert upper_ids is not None and torch.equal(lower_ids, upper_ids), (
                "DistilBertSEForDDOS compatibility shim: lower_ids != upper_ids -- "
                "this dataset's tokenizer uses real RMT soft-interpolation, which "
                "the original (unmodified) DDoSBERT/TinyBERT architecture does not "
                "support. Do not use this file for that dataset."
            )
            if alphas is not None:
                assert torch.count_nonzero(alphas).item() == 0, (
                    "DistilBertSEForDDOS compatibility shim: alphas are not all-zero -- "
                    "real RMT interpolation is active on this input, which the original "
                    "(unmodified) DDoSBERT/TinyBERT architecture does not support."
                )
            input_ids = lower_ids
        assert input_ids is not None, "forward() requires input_ids (or lower_ids)."

        H = self.backbone(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state  # (B,L,D)
        H = self.se(H, attention_mask)                           # SE
        m = attention_mask.unsqueeze(-1).float() if attention_mask is not None else torch.ones_like(H[..., :1])
        pooled = (H * m).sum(1) / m.sum(1).clamp_min(1e-6)      # masked mean pool
        return self.cls(self.dropout(pooled))