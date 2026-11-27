#!/usr/bin/env python3
"""
Test script to verify forward pass, loss calculation, and backward pass work correctly.
Run this locally BEFORE submitting the full training job.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

import torch
import numpy as np
from torch.utils.data import DataLoader
import traceback

# Import project modules
try:
    from preprocess_tokenize import TokenizedDataset
    from se_distilbert import DistilBertSEForDDOS
    import config
    print("✅ Successfully imported all project modules")
except Exception as e:
    print(f"❌ Failed to import modules: {e}")
    traceback.print_exc()
    sys.exit(1)

def compute_class_weights(labels, device):
    """Compute class weights for imbalanced data"""
    from sklearn.utils.class_weight import compute_class_weight
    class_weights = compute_class_weight(
        'balanced',
        classes=np.unique(labels),
        y=labels
    )
    return torch.tensor(class_weights, dtype=torch.float32).to(device)

def test_data_loading():
    """Test that tokenized data loads correctly"""
    print("\n" + "="*80)
    print("TEST 1: Data Loading")
    print("="*80)
    try:
        train_data = TokenizedDataset("train")
        print(f"✅ Train dataset loaded: {len(train_data)} samples")
        print(f"   Labels shape: {train_data.labels.shape}")
        print(f"   Unique labels: {torch.unique(train_data.labels)}")
        print(f"   Class distribution: {torch.bincount(train_data.labels.long())}")
        
        # Get first sample
        sample = train_data[0]
        print(f"   Sample keys: {sample.keys()}")
        for key, val in sample.items():
            if isinstance(val, torch.Tensor):
                print(f"     {key}: shape={val.shape}, dtype={val.dtype}, sample_value={val[0] if val.numel() > 0 else 'empty'}")
        return train_data
    except Exception as e:
        print(f"❌ Data loading failed: {e}")
        traceback.print_exc()
        return None

def test_model_initialization():
    """Test that model initializes correctly"""
    print("\n" + "="*80)
    print("TEST 2: Model Initialization")
    print("="*80)
    try:
        num_labels = 2
        model = DistilBertSEForDDOS(
            name=config.MODEL_NAME,
            num_labels=num_labels,
            r=config.SE_REDUCTION_RATIO,
            dropout=config.SE_DROPOUT,
            activation=config.SE_ACTIVATION
        )
        print(f"✅ Model initialized: {config.MODEL_NAME}")
        print(f"   Total parameters: {sum(p.numel() for p in model.parameters()):,}")
        print(f"   Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
        
        device = torch.device(config.DEVICE)
        model = model.to(device)
        print(f"   Model moved to device: {device}")
        return model, device
    except Exception as e:
        print(f"❌ Model initialization failed: {e}")
        traceback.print_exc()
        return None, None

def test_forward_pass(model, device, train_data):
    """Test forward pass with a small batch"""
    print("\n" + "="*80)
    print("TEST 3: Forward Pass")
    print("="*80)
    try:
        # Create a tiny dataloader (2 samples only)
        tiny_loader = DataLoader(
            train_data,
            batch_size=2,
            shuffle=False,
            num_workers=0,
            pin_memory=False
        )
        
        batch = next(iter(tiny_loader))
        print(f"✅ Batch loaded successfully")
        print(f"   Batch keys: {batch.keys()}")
        
        # Move to device
        lower_ids = batch['lower_ids'].to(device, non_blocking=True)
        upper_ids = batch['upper_ids'].to(device, non_blocking=True)
        alphas = batch['alphas'].to(device, non_blocking=True)
        attention_mask = batch['attention_mask'].to(device, non_blocking=True)
        labels = batch['label'].to(device, non_blocking=True).long()
        
        print(f"   Input tensors moved to {device}")
        print(f"     lower_ids: {lower_ids.shape}, dtype={lower_ids.dtype}")
        print(f"     upper_ids: {upper_ids.shape}, dtype={upper_ids.dtype}")
        print(f"     alphas: {alphas.shape}, dtype={alphas.dtype}")
        print(f"     attention_mask: {attention_mask.shape}, dtype={attention_mask.dtype}")
        print(f"     labels: {labels.shape}, dtype={labels.dtype}, unique={torch.unique(labels)}")
        
        # Forward pass
        model.eval()
        with torch.no_grad():
            outputs = model(
                lower_ids=lower_ids,
                upper_ids=upper_ids,
                alphas=alphas,
                attention_mask=attention_mask
            )
        
        print(f"✅ Forward pass successful")
        print(f"   Logits shape: {outputs.shape}, dtype={outputs.dtype}")
        print(f"   Logits value range: [{outputs.min():.4f}, {outputs.max():.4f}]")
        
        return batch, lower_ids, upper_ids, alphas, attention_mask, labels, outputs
    except Exception as e:
        print(f"❌ Forward pass failed: {e}")
        traceback.print_exc()
        return None

def test_loss_calculation(model, device, train_data):
    """Test loss calculation"""
    print("\n" + "="*80)
    print("TEST 4: Loss Calculation")
    print("="*80)
    try:
        # Get class weights
        class_weights = compute_class_weights(np.array(train_data.labels), device)
        print(f"✅ Class weights computed: {class_weights}")
        
        # Create tiny dataloader
        tiny_loader = DataLoader(
            train_data,
            batch_size=2,
            shuffle=False,
            num_workers=0,
            pin_memory=False
        )
        
        batch = next(iter(tiny_loader))
        
        # Move to device
        lower_ids = batch['lower_ids'].to(device, non_blocking=True)
        upper_ids = batch['upper_ids'].to(device, non_blocking=True)
        alphas = batch['alphas'].to(device, non_blocking=True)
        attention_mask = batch['attention_mask'].to(device, non_blocking=True)
        labels = batch['label'].to(device, non_blocking=True).long()
        
        # Forward pass
        model.eval()
        with torch.no_grad():
            outputs = model(
                lower_ids=lower_ids,
                upper_ids=upper_ids,
                alphas=alphas,
                attention_mask=attention_mask
            )
        
        # Calculate loss
        loss_fct = torch.nn.CrossEntropyLoss(weight=class_weights)
        loss = loss_fct(outputs.view(-1, outputs.size(-1)), labels.view(-1))
        
        print(f"✅ Loss calculation successful")
        print(f"   Loss value: {loss.item():.6f}")
        print(f"   Loss dtype: {loss.dtype}")
        
        return loss
    except Exception as e:
        print(f"❌ Loss calculation failed: {e}")
        traceback.print_exc()
        return None

def test_backward_pass(model, device, train_data):
    """Test backward pass and gradient computation"""
    print("\n" + "="*80)
    print("TEST 5: Backward Pass & Gradients")
    print("="*80)
    try:
        model.train()
        
        # Get class weights
        class_weights = compute_class_weights(np.array(train_data.labels), device)
        
        # Create optimizer
        optimizer = torch.optim.AdamW(model.parameters(), lr=config.LEARNING_RATE)
        
        # Create tiny dataloader
        tiny_loader = DataLoader(
            train_data,
            batch_size=2,
            shuffle=False,
            num_workers=0,
            pin_memory=False
        )
        
        batch = next(iter(tiny_loader))
        
        # Move to device
        lower_ids = batch['lower_ids'].to(device, non_blocking=True)
        upper_ids = batch['upper_ids'].to(device, non_blocking=True)
        alphas = batch['alphas'].to(device, non_blocking=True)
        attention_mask = batch['attention_mask'].to(device, non_blocking=True)
        labels = batch['label'].to(device, non_blocking=True).long()
        
        # Zero gradients
        optimizer.zero_grad()
        
        # Forward pass
        outputs = model(
            lower_ids=lower_ids,
            upper_ids=upper_ids,
            alphas=alphas,
            attention_mask=attention_mask
        )
        
        # Calculate loss
        loss_fct = torch.nn.CrossEntropyLoss(weight=class_weights)
        loss = loss_fct(outputs.view(-1, outputs.size(-1)), labels.view(-1))
        
        print(f"✅ Forward pass successful, loss={loss.item():.6f}")
        
        # Backward pass
        loss.backward()
        print(f"✅ Backward pass successful")
        
        # Check gradients
        total_grad_norm = 0
        non_zero_grads = 0
        for p in model.parameters():
            if p.grad is not None:
                total_grad_norm += p.grad.data.norm(2).item() ** 2
                if p.grad.data.abs().max() > 0:
                    non_zero_grads += 1
        
        total_grad_norm = total_grad_norm ** 0.5
        print(f"   Total gradient norm: {total_grad_norm:.6f}")
        print(f"   Parameters with non-zero gradients: {non_zero_grads}")
        
        # Optimizer step
        optimizer.step()
        print(f"✅ Optimizer step successful")
        
        return True
    except Exception as e:
        print(f"❌ Backward pass failed: {e}")
        traceback.print_exc()
        return False

def main():
    print("\n" + "="*80)
    print("FORWARD PASS TEST SUITE")
    print("="*80)
    print(f"Device: {config.DEVICE}")
    print(f"Model: {config.MODEL_NAME}")
    print(f"Batch size: {config.BATCH_SIZE}")
    print(f"Max sequence length: {config.MAX_SEQ_LEN}")
    
    # Test 1: Data loading
    train_data = test_data_loading()
    if train_data is None:
        print("\n❌ FATAL: Cannot load data. Stopping tests.")
        sys.exit(1)
    
    # Test 2: Model initialization
    model, device = test_model_initialization()
    if model is None or device is None:
        print("\n❌ FATAL: Cannot initialize model. Stopping tests.")
        sys.exit(1)
    
    # Test 3: Forward pass
    forward_result = test_forward_pass(model, device, train_data)
    if forward_result is None:
        print("\n❌ FATAL: Forward pass failed. Stopping tests.")
        sys.exit(1)
    
    # Test 4: Loss calculation
    loss = test_loss_calculation(model, device, train_data)
    if loss is None:
        print("\n❌ FATAL: Loss calculation failed. Stopping tests.")
        sys.exit(1)
    
    # Test 5: Backward pass
    backward_ok = test_backward_pass(model, device, train_data)
    if not backward_ok:
        print("\n❌ FATAL: Backward pass failed. Stopping tests.")
        sys.exit(1)
    
    # Summary
    print("\n" + "="*80)
    print("✅ ALL TESTS PASSED!")
    print("="*80)
    print("\nYou can now safely submit the training job.")
    print("="*80 + "\n")

if __name__ == "__main__":
    main()
