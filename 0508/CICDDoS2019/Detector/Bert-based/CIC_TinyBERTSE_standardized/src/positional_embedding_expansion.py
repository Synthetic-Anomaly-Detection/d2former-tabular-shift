import torch
import torch.nn as nn
from transformers import AutoModelForSequenceClassification, DistilBertConfig
import config

def expand_positional_embeddings(model, new_max_positions):
    print(f"Expanding positional embeddings from {config.ORIGINAL_MAX_POSITIONS} to {new_max_positions}...")
    current_pos_embeddings = model.distilbert.embeddings.position_embeddings
    current_size = current_pos_embeddings.num_embeddings
    embedding_dim = current_pos_embeddings.embedding_dim
    print(f"Current embedding size: {current_size}, Target size: {new_max_positions}")
    new_pos_embeddings = nn.Embedding(new_max_positions, embedding_dim)
    with torch.no_grad():
        if current_size <= new_max_positions:
            new_pos_embeddings.weight[:current_size] = current_pos_embeddings.weight
        else:
            new_pos_embeddings.weight[:new_max_positions] = current_pos_embeddings.weight[:new_max_positions]
        for pos in range(current_size, new_max_positions):
            source_pos = pos % config.ORIGINAL_MAX_POSITIONS
            new_pos_embeddings.weight[pos] = current_pos_embeddings.weight[source_pos]
    model.distilbert.embeddings.position_embeddings = new_pos_embeddings
    model.config.max_position_embeddings = new_max_positions
    print(f"Positional embeddings expanded successfully!")
    return model

def create_model_with_expanded_embeddings(num_labels):
    print("Creating DistilBERT model with expanded positional embeddings...")
    print(f"Target sequence length: {config.MAX_SEQ_LEN}")
    if config.EXPAND_POSITIONAL_EMBEDDINGS:
        custom_config = DistilBertConfig.from_pretrained(
            config.MODEL_NAME,
            num_labels=num_labels,
            max_position_embeddings=config.MAX_SEQ_LEN,
            dropout=config.HIDDEN_DROPOUT_PROB,
            attention_dropout=config.ATTENTION_PROB_DROPOUT,
            seq_classif_dropout=config.CLASSIFIER_DROPOUT,
            ignore_mismatched_sizes=True
        )
        print(f"Custom config max_position_embeddings: {custom_config.max_position_embeddings}")
        print(f"Hidden dropout: {custom_config.dropout}")
        print(f"Attention dropout: {custom_config.attention_dropout}")
        print(f"Classifier dropout: {custom_config.seq_classif_dropout}")
        model = AutoModelForSequenceClassification.from_pretrained(
            config.MODEL_NAME,
            config=custom_config,
            ignore_mismatched_sizes=True
        )
        model.config.max_position_embeddings = config.MAX_SEQ_LEN
        expand_positional_embeddings(model, config.MAX_SEQ_LEN)
        print(f"Final model config max_position_embeddings: {model.config.max_position_embeddings}")
        print(f"Final positional embedding size: {model.distilbert.embeddings.position_embeddings.num_embeddings}")
    else:
        custom_config = DistilBertConfig.from_pretrained(
            config.MODEL_NAME,
            num_labels=num_labels,
            dropout=config.HIDDEN_DROPOUT_PROB,
            attention_dropout=config.ATTENTION_PROB_DROPOUT,
            seq_classif_dropout=config.CLASSIFIER_DROPOUT,
            ignore_mismatched_sizes=True
        )
        print(f"Standard config max_position_embeddings: {custom_config.max_position_embeddings}")
        print(f"Hidden dropout: {custom_config.dropout}")
        print(f"Attention dropout: {custom_config.attention_dropout}")
        print(f"Classifier dropout: {custom_config.seq_classif_dropout}")
        model = AutoModelForSequenceClassification.from_pretrained(
            config.MODEL_NAME,
            config=custom_config,
            ignore_mismatched_sizes=True
        )
    return model

def verify_positional_embeddings(model):
    current_max_positions = model.distilbert.embeddings.position_embeddings.num_embeddings
    expected_max_positions = config.MAX_SEQ_LEN
    print(f"Verifying positional embeddings:")
    print(f"  Current max positions: {current_max_positions}")
    print(f"  Expected max positions: {expected_max_positions}")
    if current_max_positions >= expected_max_positions:
        print("  ✓ Positional embeddings verification passed!")
        return True
    else:
        print("  ✗ Positional embeddings verification failed!")
        return False 