"""
Positional embedding expansion for DistilBertSEForDDOS (TinyBERT backbone).

The model is created as:
    DistilBertSEForDDOS → self.backbone = AutoModel.from_pretrained(name)

For TinyBERT (BERT-family), positional embeddings are at:
    model.backbone.embeddings.position_embeddings   (nn.Embedding)
    model.backbone.embeddings.position_ids           (buffer, shape [1, max_pos])

This module provides expand_positional_embeddings(model, new_max_positions) which
is called from train_val.py after the model is created, before model.to(device).
"""

import torch
import torch.nn as nn
import config


def expand_positional_embeddings(model, new_max_positions):
    """Expand positional embeddings of model.backbone to new_max_positions.

    Copies existing weights [0..current_size-1] as-is, then fills extra positions
    by cycling through the original range (wrap-around interpolation).
    Also updates the position_ids buffer (BERT-family only; DistilBERT has no buffer).

    Args:
        model: DistilBertSEForDDOS instance (backbone at model.backbone)
        new_max_positions: int, target number of positions (e.g. 600)

    Returns:
        model (modified in-place, returned for chaining)
    """
    backbone = model.backbone
    current_pos_emb = backbone.embeddings.position_embeddings
    current_size = current_pos_emb.num_embeddings
    embedding_dim = current_pos_emb.embedding_dim

    print(f"[PosEmb] Expanding positional embeddings: {current_size} → {new_max_positions}")

    if current_size >= new_max_positions:
        print(f"[PosEmb] No expansion needed (current_size={current_size} >= target={new_max_positions})")
        return model

    new_pos_emb = nn.Embedding(new_max_positions, embedding_dim)
    with torch.no_grad():
        # Copy existing weights verbatim
        new_pos_emb.weight[:current_size] = current_pos_emb.weight
        # Fill extra positions by cycling
        for pos in range(current_size, new_max_positions):
            source_pos = pos % current_size
            new_pos_emb.weight[pos] = current_pos_emb.weight[source_pos]

    backbone.embeddings.position_embeddings = new_pos_emb
    backbone.config.max_position_embeddings = new_max_positions

    # BERT-family keeps a position_ids buffer (DistilBERT does not).
    # Must also resize token_type_ids — it's the same size and gets sliced+expanded in forward().
    if hasattr(backbone.embeddings, 'position_ids'):
        try:
            backbone.embeddings.register_buffer(
                'position_ids',
                torch.arange(new_max_positions).expand((1, -1)).contiguous(),
                persistent=False,
            )
        except TypeError:
            backbone.embeddings.register_buffer(
                'position_ids',
                torch.arange(new_max_positions).expand((1, -1)).contiguous(),
            )
        print(f"[PosEmb] Updated position_ids buffer to length {new_max_positions}")

    if hasattr(backbone.embeddings, 'token_type_ids'):
        try:
            backbone.embeddings.register_buffer(
                'token_type_ids',
                torch.zeros((1, new_max_positions), dtype=torch.long),
                persistent=False,
            )
        except TypeError:
            backbone.embeddings.register_buffer(
                'token_type_ids',
                torch.zeros((1, new_max_positions), dtype=torch.long),
            )
        print(f"[PosEmb] Updated token_type_ids buffer to length {new_max_positions}")

    print(f"[PosEmb] Done. New embedding size: "
          f"{backbone.embeddings.position_embeddings.num_embeddings}")
    return model


def verify_positional_embeddings(model):
    """Verify that the backbone positional embeddings cover MAX_SEQ_LEN."""
    current = model.backbone.embeddings.position_embeddings.num_embeddings
    expected = config.MAX_SEQ_LEN
    print(f"[PosEmb] Verify: current={current}, expected>={expected}")
    if current >= expected:
        print("[PosEmb] ✓ Verification passed")
        return True
    else:
        print("[PosEmb] ✗ Verification FAILED — sequences longer than positional range will error")
        return False
