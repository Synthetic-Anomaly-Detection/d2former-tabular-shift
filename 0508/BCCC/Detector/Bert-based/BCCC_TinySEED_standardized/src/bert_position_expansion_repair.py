"""
Architecture-compatible positional-embedding expansion for a correctly-
loaded HuggingFace BertModel (e.g. huawei-noah/TinyBERT_General_6L_768D).

This is the REPAIR for the upstream TinySEED-lab/TinySEED-TinyBERT defect
(see se_distilbert.py's module docstring and PROVENANCE_BCCC_REPAIR.md):
the original LongSeqtext_BCCC_TinyBERTSE/src/positional_embedding_expansion.py
only worked correctly when paired with the (buggy) DistilBertConfig-based
loader -- it operated on whatever mismatched/randomly-initialized skeleton
that loader produced. This module operates on an ALREADY-CORRECTLY-LOADED
BertModel instead, in place, touching only the positional embedding table
and the buffers that must track it (position_ids, token_type_ids). No
other parameter is read or modified.

Policy (preserved verbatim from the upstream repo's stated intent):
  - positions 0..511 (the pretrained range): copied exactly, unchanged.
  - positions 512..target-1: source_position = position % 512 (wrap-around
    reuse of the original 512 learned positions).
"""
import torch
import torch.nn as nn


def expand_bert_position_embeddings(backbone, new_max_positions: int) -> None:
    """Expand backbone.embeddings.position_embeddings from its current size
    to new_max_positions, in place. backbone is a HF BertModel (or
    architecturally compatible) instance, already carrying its real
    pretrained weights -- this function never (re)initializes anything
    other than the newly-added position rows."""
    pos_emb = backbone.embeddings.position_embeddings
    orig_size = pos_emb.num_embeddings
    embedding_dim = pos_emb.embedding_dim

    if orig_size >= new_max_positions:
        print(f"[bert_position_expansion_repair] no expansion needed "
              f"(current={orig_size} >= target={new_max_positions})")
        return

    new_pos_emb = nn.Embedding(new_max_positions, embedding_dim)
    with torch.no_grad():
        # positions 0..orig_size-1: copied exactly
        new_pos_emb.weight[:orig_size] = pos_emb.weight
        # positions orig_size..new_max_positions-1: source_position = position % orig_size
        for position in range(orig_size, new_max_positions):
            source_position = position % orig_size
            new_pos_emb.weight[position] = pos_emb.weight[source_position]

    backbone.embeddings.position_embeddings = new_pos_emb
    backbone.config.max_position_embeddings = new_max_positions

    # BERT-family buffers that must track the new length.
    if hasattr(backbone.embeddings, "position_ids"):
        backbone.embeddings.register_buffer(
            "position_ids",
            torch.arange(new_max_positions).expand((1, -1)),
            persistent=False,
        )
    if hasattr(backbone.embeddings, "token_type_ids"):
        backbone.embeddings.register_buffer(
            "token_type_ids",
            torch.zeros((1, new_max_positions), dtype=torch.long),
            persistent=False,
        )

    print(f"[bert_position_expansion_repair] expanded {orig_size} -> "
          f"{new_max_positions} (rows 0..{orig_size-1} copied exactly, "
          f"rows {orig_size}..{new_max_positions-1} via position % {orig_size})")
