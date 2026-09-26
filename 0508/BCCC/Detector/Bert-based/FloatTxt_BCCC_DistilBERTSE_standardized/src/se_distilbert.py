import torch
import torch.nn as nn
from transformers import AutoModel


class IntraFeatureAttention(nn.Module):
    """IFA from TP-BERTa: self-attention across feature token positions only.

    Sequence layout: [CLS] f1 [SEP] f2 [SEP] ... fn [SEP] [PAD...]
    Feature positions are at indices 1, 3, 5, ..., 2n-1.
    """
    def __init__(self, d_model, n_features, n_heads=4, dropout=0.1):
        super().__init__()
        feat_pos = torch.arange(1, 1 + n_features * 2, 2)  # [1,3,5,...,2n-1]
        self.register_buffer('feat_pos', feat_pos)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, embeds):               # embeds: (B, L, D)
        feats = embeds[:, self.feat_pos, :]  # (B, n_feat, D)
        attn_out, _ = self.attn(feats, feats, feats)
        feats_new = self.norm(feats + self.drop(attn_out))
        # Write updated features back; zeros at all other positions → add delta
        B, L, D = embeds.shape
        delta = embeds.new_zeros(B, L, D)
        delta[:, self.feat_pos, :] = feats_new - feats
        return embeds + delta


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

def _expand_position_embeddings(backbone, new_max_positions: int) -> None:
    """Expand DistilBERT positional embeddings + position_ids buffer beyond 512."""
    pos_emb = backbone.embeddings.position_embeddings
    orig_size, emb_dim = pos_emb.num_embeddings, pos_emb.embedding_dim
    if orig_size >= new_max_positions:
        return
    new_emb = nn.Embedding(new_max_positions, emb_dim)
    with torch.no_grad():
        new_emb.weight[:orig_size] = pos_emb.weight
        for pos in range(orig_size, new_max_positions):
            new_emb.weight[pos] = pos_emb.weight[pos % orig_size]
    backbone.embeddings.position_embeddings = new_emb
    backbone.config.max_position_embeddings = new_max_positions
    # Also update the position_ids buffer used in Embeddings.forward()
    if hasattr(backbone.embeddings, "position_ids"):
        backbone.embeddings.register_buffer(
            "position_ids",
            torch.arange(new_max_positions).expand((1, -1)),
            persistent=False,
        )


class DistilBertSEForDDOS(nn.Module):
    def __init__(self, name, num_labels, r, dropout, activation,
                 n_features=0, ifa_n_heads=4, ifa_dropout=0.1,
                 max_seq_len=512):
        super().__init__()
        self.backbone = AutoModel.from_pretrained(name)   # DistilBertModel
        if max_seq_len > self.backbone.config.max_position_embeddings:
            _expand_position_embeddings(self.backbone, max_seq_len)
        d = self.backbone.config.hidden_size
        self.ifa = IntraFeatureAttention(d, n_features, n_heads=ifa_n_heads, dropout=ifa_dropout) if n_features > 0 else None
        # SE (squeeze-and-excitation) attention intentionally removed --
        # user directive: standardized runs use vanilla DistilBERT/TinyBERT
        # (kept: RMT embedding-interpolation input scheme + IFA feature
        # cross-attention, since those are the input representation, not
        # an attention-enhancement bolt-on). r/dropout/activation args are
        # still accepted for call-site compatibility but no longer used to
        # build an SE block.
        self.dropout = nn.Dropout(dropout)
        self.cls = nn.Linear(d, num_labels)

    def forward(self, input_ids=None, attention_mask=None,
                lower_ids=None, upper_ids=None, alphas=None, **kw):
        if lower_ids is not None:
            # RMT: soft word-embedding interpolation
            wemb = self.backbone.embeddings.word_embeddings
            lo_e = wemb(lower_ids)                    # (B, L, D)
            hi_e = wemb(upper_ids)                    # (B, L, D)
            a    = alphas.unsqueeze(-1).float()        # (B, L, 1)
            inputs_embeds = (1.0 - a) * lo_e + a * hi_e
            if self.ifa is not None:
                inputs_embeds = self.ifa(inputs_embeds)   # IFA: feature cross-attention
            H = self.backbone(inputs_embeds=inputs_embeds,
                              attention_mask=attention_mask).last_hidden_state
        else:
            wemb = self.backbone.embeddings.word_embeddings
            embeds = wemb(input_ids)
            if self.ifa is not None:
                embeds = self.ifa(embeds)
            H = self.backbone(inputs_embeds=embeds,
                              attention_mask=attention_mask).last_hidden_state
        m = attention_mask.unsqueeze(-1).float() if attention_mask is not None else torch.ones_like(H[..., :1])
        pooled = (H * m).sum(1) / m.sum(1).clamp_min(1e-6)      # masked mean pool
        return self.cls(self.dropout(pooled))