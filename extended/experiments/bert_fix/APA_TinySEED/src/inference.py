import os
import sys

import torch
from torch.utils.data import DataLoader
import pandas as pd
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix, classification_report

from preprocess_tokenize import TokenizedDataset
import config
import numpy as np
import time

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
SHARED_SDN_SRC = "/path/to/storage/PythonProject/Adversarial/0508/SDN/Detector/Bert-based/FullSeq_SDN_TinyBERTSE/src"
for search_path in (CURRENT_DIR, SHARED_SDN_SRC):
    if search_path not in sys.path:
        sys.path.append(search_path)

from se_distilbert import DistilBertSEForDDOS

def main():
    """Main inference function for DDoS detection evaluation."""
    # Print config information
    print(f"[CONFIG] Model: {config.MODEL_NAME}, MaxSeqLen: {config.MAX_SEQ_LEN}, BatchSize: {config.INFERENCE_BATCH_SIZE}, DataPath: {config.DATA_PATH}")
    
    # Load test data from the split
    print(f"[DEBUG] Loading tokenized data from: {os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'tokenized_data'))}")
    test_data = TokenizedDataset("test")
    test_loader = DataLoader(test_data, batch_size=config.INFERENCE_BATCH_SIZE, shuffle=False)

    print(f"Loaded test dataset with {len(test_data)} samples")

    # Determine number of classes from the tokenized dataset
    _lbl = test_data.labels
    num_classes = int(torch.unique(_lbl).numel()) if hasattr(_lbl, 'unique') else len(set(_lbl))
    print(f"Number of classes detected from tokenized dataset: {num_classes}")
    _unique = sorted(torch.unique(_lbl).tolist()) if hasattr(_lbl, 'unique') else sorted(set(_lbl))
    print(f"Unique labels: {_unique}")
    
    # Create the SE DistilBERT model (same as training)
    print("Creating SE DistilBERT model for inference...")
    model = DistilBertSEForDDOS(
        name=config.MODEL_NAME,
        num_labels=num_classes,
        r=config.SE_REDUCTION_RATIO,
        dropout=config.SE_DROPOUT,
        activation=config.SE_ACTIVATION
    )
    
    # Load the trained weights
    checkpoint_path = os.path.join(config.MODEL_SAVE_DIR, "best_model_checkpoint.pt")
    if os.path.exists(checkpoint_path):
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"Loaded checkpoint from epoch {checkpoint['epoch']} from {config.MODEL_SAVE_DIR}")
    else:
        # Try to load the final model when best checkpoint doesn't exist (VAL_RATIO = 0 case)
        final_model_path = os.path.join(config.MODEL_SAVE_DIR, "distilbert_ddos_final", "pytorch_model.bin")
        if os.path.exists(final_model_path):
            print(f"Loading final model from {final_model_path}")
            state_dict = torch.load(final_model_path, map_location='cpu')
            model.load_state_dict(state_dict)
            print("Successfully loaded final model state dict")
        else:
            print(f"Warning: Neither best_model_checkpoint.pt nor distilbert_ddos_final/pytorch_model.bin found!")
            print(f"Available files in {config.MODEL_SAVE_DIR}:")
            if os.path.exists(config.MODEL_SAVE_DIR):
                for file in os.listdir(config.MODEL_SAVE_DIR):
                    print(f"  - {file}")
            return
    
    device = torch.device(config.DEVICE)
    model.to(device)
    model.eval()

    print(f"Model loaded with expanded positional embeddings")
    print(f"Inference on {'GPU' if torch.cuda.is_available() else 'CPU'}")

    predictions = []
    true_labels = []
    
    print(f"Running inference on {len(test_data)} samples...")
    num_batches = len(test_loader)
    start_time = time.time()
    with torch.no_grad():
        for batch_idx, batch in enumerate(test_loader):
            lower_ids      = batch['lower_ids'].to(device)
            upper_ids      = batch['upper_ids'].to(device)
            alphas         = batch['alphas'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            label = batch['label'].to(device)
            outputs = model(lower_ids=lower_ids, upper_ids=upper_ids, alphas=alphas, attention_mask=attention_mask)
            logits = outputs  # SE DistilBERT returns tensor directly, not object with .logits
            preds = torch.argmax(logits, dim=1)
            
            predictions.extend(preds.cpu().numpy())
            true_labels.extend(label.cpu().numpy())
            
            # Minimal progress tracking
            if (batch_idx + 1) % 500 == 0:
                progress = (batch_idx + 1) / num_batches * 100
                print(f"  Inference: {progress:.0f}%")

    end_time = time.time()
    inference_time = end_time - start_time
    avg_inference_time = inference_time / len(test_data)
    avg_inference_time_ms = avg_inference_time * 1000  # Convert to milliseconds
    
    print(f"Inference completed in {inference_time:.2f} seconds")
    print(f"Average inference time per sample: {avg_inference_time_ms:.2f} milliseconds")

    # Calculate metrics
    accuracy = accuracy_score(true_labels, predictions)
    precision_weighted, recall_weighted, f1_weighted, _ = precision_recall_fscore_support(true_labels, predictions, average='weighted')
    precision_macro, recall_macro, f1_macro, _ = precision_recall_fscore_support(true_labels, predictions, average='macro')
    precision_micro, recall_micro, f1_micro, _ = precision_recall_fscore_support(true_labels, predictions, average='micro')
    conf_matrix = confusion_matrix(true_labels, predictions)

    # Calculate average inference time per sample
    # avg_inference_time = (inference_time / len(test_data))  # seconds

    print(f"\n" + "="*60)
    print("INFERENCE RESULTS")
    print("="*60)
    
    # Overall metrics
    print(f"Overall Accuracy: {accuracy:.4f}")
    print(f"Weighted F1-Score: {f1_weighted:.4f}")
    print(f"Weighted Precision: {precision_weighted:.4f}")
    print(f"Weighted Recall: {recall_weighted:.4f}")
    print(f"Macro F1-Score: {f1_macro:.4f}")
    print(f"Micro F1-Score: {f1_micro:.4f}")
    print(f"Average Inference Time per Sample: {avg_inference_time_ms:.2f} milliseconds")
    
    # Get class names directly from the tokenized dataset
    _lbl2 = test_data.labels
    unique_labels = sorted(torch.unique(_lbl2).tolist()) if hasattr(_lbl2, 'unique') else sorted(set(_lbl2))
    
    # Create class names based on the actual labels in the dataset
    class_names = []
    for label in unique_labels:
        # Use the actual label values as class names
        class_names.append(f"Class_{label}")
    
    print(f"Classes found in dataset: {unique_labels}")
    print(f"Class names: {class_names}")
    
    print(f"\n" + "-"*60)
    print("CONFUSION MATRIX")
    print("-"*60)
    
    # Print confusion matrix with labels
    print("Confusion Matrix (True Label vs Predicted Label):")
    print()
    
    # Print header row with predicted labels
    header = "True\\Pred"
    for class_name in class_names:
        header += f" | {class_name:>10}"
    print(header)
    print("-" * len(header))
    
    # Print each row with true label and values
    for i, true_class in enumerate(class_names):
        row = f"{true_class:>10}"
        for j in range(len(class_names)):
            row += f" | {conf_matrix[i, j]:>10}"
        print(row)
    
    print()
    print("Legend:")
    print("- Rows: True Labels")
    print("- Columns: Predicted Labels")
    print("- Values: Number of samples")
    print("- Diagonal: Correct predictions")
    print("- Off-diagonal: Misclassifications")
    
    print(f"\n" + "-"*60)
    print("DETAILED CLASSIFICATION REPORT")
    print("-"*60)
    
    # Generate and print classification report
    class_report = classification_report(
        true_labels, 
        predictions, 
        target_names=class_names,
        digits=4,
        zero_division=0
    )
    print(class_report)
    
    # Per-class metrics breakdown
    print(f"\n" + "-"*60)
    print("PER-CLASS METRICS BREAKDOWN")
    print("-"*60)
    
    precision, recall, f1, support = precision_recall_fscore_support(true_labels, predictions, average=None)
    # Convert to numpy arrays to ensure proper indexing
    precision = np.array(precision)
    recall = np.array(recall)
    f1 = np.array(f1)
    support = np.array(support)
    
    for i, class_name in enumerate(class_names):
        print(f"{class_name:15} | Precision: {precision[i]:.4f} | Recall: {recall[i]:.4f} | F1: {f1[i]:.4f} | Support: {support[i]}")
    
    print(f"\n" + "="*60)
    print("INFERENCE COMPLETED")
    print("="*60)
    print(f"Average inference time per sample: {avg_inference_time_ms:.2f} milliseconds")
    print("="*60)

if __name__ == "__main__":
    main()