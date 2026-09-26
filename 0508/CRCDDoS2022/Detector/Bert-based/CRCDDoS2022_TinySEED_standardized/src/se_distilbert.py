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
        super().__init__()
        # n_features / ifa_n_heads / ifa_dropout / max_seq_len are accepted
        # ONLY for call-site compatibility with the shared standardized eval
        # driver (run_bert_synthetic_eval_standardized.py), which always
        # instantiates every BERT detector with this signature. The official
        # TinySEED architecture has no IFA module and sizes its positional
        # embeddings from config.MAX_SEQ_LEN / config.EXPAND_POSITIONAL_
        # EMBEDDINGS, never from a kwarg. Fail loudly if IFA is actually
        # requested rather than silently ignoring it.
        assert not n_features, (
            "official TinySEED (this file) has no IFA module; got "
            f"n_features={n_features}. This checkpoint/config is not a TinySEED model."
        )
        self.backbone = AutoModel.from_pretrained(name, revision="8b6152f3be8ab89055dea2d040cebb9591d97ef6")   # DistilBertModel -- TinyBERT revision pinned
        d = self.backbone.config.hidden_size
        self.se = SE_TransformerHidden(d, r=r, dropout=dropout, activation=activation)
        self.dropout = nn.Dropout(dropout)
        self.cls = nn.Linear(d, num_labels)


    def forward(self, input_ids=None, attention_mask=None,
                lower_ids=None, upper_ids=None, alphas=None, **kw):
        # Compatibility shim ONLY (added for the standardized manifest
        # pipeline's calling convention): the official TinySEED forward()
        # took plain (input_ids, attention_mask). The standardized
        # dataloader calls (lower_ids, upper_ids, alphas, attention_mask)
        # to support RMT on other detector families -- this model never
        # performs soft interpolation itself, so lower_ids/upper_ids must
        # be identical and alphas must be all-zero, or this fails loudly
        # rather than silently computing something wrong.
        if lower_ids is not None:
            assert upper_ids is not None and torch.equal(lower_ids, upper_ids), (
                "TinySEED compatibility shim: lower_ids != upper_ids -- "
                "this dataset's tokenizer uses real RMT soft-interpolation, "
                "which the official TinySEED architecture does not support."
            )
            if alphas is not None:
                assert torch.count_nonzero(alphas).item() == 0, (
                    "TinySEED compatibility shim: alphas not all-zero -- "
                    "real RMT interpolation is active, unsupported here."
                )
            input_ids = lower_ids
        assert input_ids is not None, "forward() requires input_ids (or lower_ids)."
        H = self.backbone(input_ids=input_ids, attention_mask=attention_mask, **kw).last_hidden_state  # (B,L,D)
        H = self.se(H, attention_mask)                           # SE
        m = attention_mask.unsqueeze(-1).float() if attention_mask is not None else torch.ones_like(H[..., :1])
        pooled = (H * m).sum(1) / m.sum(1).clamp_min(1e-6)      # masked mean pool
        return self.cls(self.dropout(pooled)) 