import torch
from torch.utils.data import DataLoader
from transformers.optimization import get_cosine_schedule_with_warmup, get_linear_schedule_with_warmup
from preprocess_tokenize import TokenizedDataset
import config
import os
import time
import numpy as np
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import balanced_accuracy_score

# Import mixed precision training components
if config.USE_MIXED_PRECISION:
    from torch.cuda.amp import GradScaler, autocast
from se_distilbert import DistilBertSEForDDOS

def configure_layer_wise_training(model):
    """
    Configure which layers should be trainable based on config settings.
    """
    if not config.LAYER_WISE_TRAINING:
        print("Layer-wise training disabled. All parameters are trainable.")
        return
    
    print(f"Configuring layer-wise training with setting: {config.TRAINABLE_LAYERS}")
    
    # First, freeze all parameters
    for param in model.parameters():
        param.requires_grad = False
    
    # Get all transformer layers
    transformer_layers = []
    for name, _ in model.named_modules():
        if 'transformer.layer' in name:
            transformer_layers.append(name)
    transformer_layers = sorted(transformer_layers)
    total_layers = len(transformer_layers)
    print(f"Total transformer layers found: {total_layers}")
    
    # Configure based on the setting
    if config.TRAINABLE_LAYERS == "all":
        # Unfreeze all parameters
        for param in model.parameters():
            param.requires_grad = True
        print("All layers are now trainable")
        
    elif config.TRAINABLE_LAYERS == "classifier_only":
        # Only train the classifier
        for name, param in model.named_parameters():
            if 'classifier' in name or 'pre_classifier' in name:
                param.requires_grad = True
        print("Only classifier layers are trainable")
        
    elif config.TRAINABLE_LAYERS.startswith("last_"):
        # Train last N layers
        try:
            num_layers = int(config.TRAINABLE_LAYERS.split("_")[1])
            if num_layers > total_layers:
                print(f"Warning: Requested {num_layers} layers but only {total_layers} available. Using all layers.")
                num_layers = total_layers
            
            # Get the last N layers
            trainable_layers = transformer_layers[-num_layers:]
            print(f"Making last {num_layers} layers trainable: {trainable_layers}")
            
            # Unfreeze these layers
            for layer_name in trainable_layers:
                for name, param in model.named_parameters():
                    if layer_name in name:
                        param.requires_grad = True
            
            # Always unfreeze classifier
            for name, param in model.named_parameters():
                if 'classifier' in name or 'pre_classifier' in name:
                    param.requires_grad = True
                    
        except (ValueError, IndexError):
            print(f"Invalid layer specification: {config.TRAINABLE_LAYERS}")
            return
            
    elif config.TRAINABLE_LAYERS == "custom":
        # Use custom layer list
        if not config.CUSTOM_TRAINABLE_LAYERS:
            print("Custom trainable layers list is empty!")
            return
        
        for layer_name in config.CUSTOM_TRAINABLE_LAYERS:
            for name, param in model.named_parameters():
                if layer_name in name:
                    param.requires_grad = True
        print(f"Custom layers made trainable: {config.CUSTOM_TRAINABLE_LAYERS}")
        
    else:
        print(f"Unknown trainable layers setting: {config.TRAINABLE_LAYERS}")
        return
    
    # Print summary of trainable parameters
    print_trainable_summary(model)

def print_trainable_summary(model):
    """Print a summary of which parameters are trainable."""
    trainable_params = []
    frozen_params = []
    
    for name, param in model.named_parameters():
        if param.requires_grad:
            trainable_params.append(name)
        else:
            frozen_params.append(name)
    
    print(f"\n=== Trainable Parameters Summary ===")
    print(f"Trainable parameters: {len(trainable_params)}")
    print(f"Frozen parameters: {len(frozen_params)}")
    
    if trainable_params:
        print("\nTrainable layers:")
        for param in trainable_params[:10]:  # Show first 10
            print(f"  - {param}")
        if len(trainable_params) > 10:
            print(f"  ... and {len(trainable_params) - 10} more")
    
    print(f"\nTotal parameters: {sum(p.numel() for p in model.parameters())}")
    print(f"Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad)}")
    print(f"Frozen parameters: {sum(p.numel() for p in model.parameters() if not p.requires_grad)}")
    print("=" * 40)

def get_optimizer_for_trainable_parameters(model, learning_rate=None):
    """
    Create an optimizer that only includes trainable parameters.
    """
    if learning_rate is None:
        learning_rate = config.LEARNING_RATE
    
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    
    if not trainable_params:
        raise ValueError("No trainable parameters found! Check layer-wise training configuration.")
    
    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=learning_rate,
        weight_decay=config.WEIGHT_DECAY
    )
    
    print(f"Optimizer created with {len(trainable_params)} parameter groups")
    return optimizer

def create_lr_scheduler(optimizer, num_training_steps):
    """
    Create learning rate scheduler based on configuration.
    """
    if not config.USE_LR_SCHEDULER:
        return None
    
    # Calculate warmup steps
    warmup_steps = int(num_training_steps * config.WARMUP_RATIO)
    
    print(f"Creating {config.SCHEDULER_TYPE} scheduler with {warmup_steps} warmup steps")
    print(f"Total training steps: {num_training_steps}")
    print(f"Warmup ratio: {config.WARMUP_RATIO}")
    
    if config.SCHEDULER_TYPE == "cosine":
        scheduler = get_cosine_schedule_with_warmup(
            optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=num_training_steps
        )
    elif config.SCHEDULER_TYPE == "linear":
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=num_training_steps
        )
    else:
        print(f"Unknown scheduler type: {config.SCHEDULER_TYPE}. Using cosine scheduler.")
        scheduler = get_cosine_schedule_with_warmup(
            optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=num_training_steps
        )
    
    return scheduler

def compute_class_weights(labels, device):
    """
    Compute class weights for imbalanced dataset to improve training.
    """
    print("\n" + "="*60)
    print("🎯 CLASS IMBALANCE ANALYSIS")
    print("="*60)
    
    # Calculate class distribution
    unique_labels = np.unique(labels)
    class_counts = np.bincount(labels.astype(int))
    total_samples = len(labels)
    
    print("Class distribution:")
    for i, (label, count) in enumerate(zip(unique_labels, class_counts)):
        percentage = (count / total_samples) * 100
        print(f"  Class {int(label)}: {count:,} samples ({percentage:.1f}%)")
    
    # Compute balanced class weights
    class_weights = compute_class_weight(
        'balanced',
        classes=unique_labels,
        y=labels
    )

    # Cap extreme weights — uncapped Suspicious weight (~3.95) forces over-prediction
    # of the minority class, severely harming Attack recall
    class_weights = np.clip(class_weights, 0.5, 2.0)

    print("\nClass weights (for balancing, capped to [0.5, 2.0]):")
    for label, weight in zip(unique_labels, class_weights):
        print(f"  Class {int(label)}: {weight:.3f}")

    print("="*60)

    # Convert to tensor and move to device
    class_weights_tensor = torch.FloatTensor(class_weights).to(device)
    return class_weights_tensor

def main():
    """Main training and validation function for DDoS detection with layer-wise training support."""
    # Print config information
    print(f"[CONFIG] Model: {config.MODEL_NAME}, MaxSeqLen: {config.MAX_SEQ_LEN}, BatchSize: {config.BATCH_SIZE}, DataPath: {config.DATA_PATH}")
    
    # Record training start time
    training_start_time = time.time()
    
    # Set PyTorch CUDA memory allocation configuration to prevent fragmentation
    import os
    os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
    
    # Create shared models directory
    os.makedirs(config.MODEL_SAVE_DIR, exist_ok=True)
    
    # Prepare data with optimized settings
    print(f"[DEBUG] Loading tokenized data from: {os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'tokenized_data'))}")
    train_data = TokenizedDataset("train")
    
    # Only create validation data if VAL_RATIO > 0
    if config.VAL_RATIO > 0.0:
        val_data = TokenizedDataset("val")
        val_loader = DataLoader(
            val_data, 
            batch_size=config.VAL_BATCH_SIZE, 
            shuffle=False,
            num_workers=config.NUM_WORKERS,
            pin_memory=config.PIN_MEMORY,
            prefetch_factor=getattr(config, 'PREFETCH_FACTOR', 2)
        )
    else:
        print("Validation skipped (VAL_RATIO = 0)")
        val_data = None
        val_loader = None
    
    train_loader = DataLoader(
        train_data, 
        batch_size=config.BATCH_SIZE, 
        shuffle=True,
        num_workers=config.NUM_WORKERS,
        pin_memory=config.PIN_MEMORY,
        prefetch_factor=getattr(config, 'PREFETCH_FACTOR', 2)
    )

    # Determine number of classes from the tokenized dataset
    num_classes = int(torch.unique(train_data.labels).numel())
    print(f"Number of classes detected from tokenized dataset: {num_classes}")
    print(f"Unique labels: {sorted(set(train_data.labels))}")

    # Instantiate the model with the correct number of labels
    # NOTE (source-diff from the standardized DistilBERT/TinyBERT-6L family):
    # the redundant post-construction expand_positional_embeddings() call
    # that lived here has been REMOVED. The official TinySEED
    # se_distilbert.py (this directory) now performs positional-embedding
    # expansion INTERNALLY, inside __init__, driven by the same
    # config.EXPAND_POSITIONAL_EMBEDDINGS / config.MAX_SEQ_LEN values --
    # exactly matching the authoritative repo's own
    # LongSeqtext_BCCC_TinyBERTSE/src/se_distilbert.py. Calling the
    # standalone expansion function a second time here would either be a
    # harmless no-op (if it early-returns on an already-expanded model) or
    # a double-expansion bug -- removed rather than relying on that
    # assumption. This is purely a call-site simplification; it does not
    # change the model's substantive architecture.
    model = DistilBertSEForDDOS(
        name=config.MODEL_NAME,
        num_labels=num_classes,
        r=config.SE_REDUCTION_RATIO,
        dropout=config.SE_DROPOUT,
        activation=config.SE_ACTIVATION
    )

    # Print model information
    print(f"Using model: {config.MODEL_NAME}")
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    
    # Configure layer-wise training if enabled
    if config.LAYER_WISE_TRAINING:
        configure_layer_wise_training(model)
    else:
        print("Full training mode: All parameters are trainable")
    
    device = torch.device(config.DEVICE)
    model.to(device)
    
    # Compute class weights to handle imbalanced dataset
    class_weights = compute_class_weights(np.array(train_data.labels), device)
    
    # Simple GPU/CPU verification
    print(f"Training on {'GPU' if torch.cuda.is_available() else 'CPU'}")
    
    # GPU monitoring setup
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name()}")
        print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
        
        def print_gpu_stats():
            """Print current GPU utilization stats"""
            if torch.cuda.is_available():
                memory_allocated = torch.cuda.memory_allocated() / 1e9
                memory_reserved = torch.cuda.memory_reserved() / 1e9
                memory_total = torch.cuda.get_device_properties(0).total_memory / 1e9
                utilization = (memory_allocated / memory_total) * 100
                print(f"GPU Memory - Allocated: {memory_allocated:.2f}GB ({utilization:.1f}%), Reserved: {memory_reserved:.2f}GB")
                
                # Check if we're using GPU efficiently
                if utilization < 50:
                    print(f"⚠️  WARNING: Low GPU utilization ({utilization:.1f}%). Consider increasing batch size!")
                elif utilization > 90:
                    print(f"✅ Excellent GPU utilization ({utilization:.1f}%)!")
                else:
                    print(f"✅ Good GPU utilization ({utilization:.1f}%)")
    else:
        def print_gpu_stats():
            pass

    # Create optimizer with trainable parameters only
    if config.LAYER_WISE_TRAINING:
        optimizer = get_optimizer_for_trainable_parameters(model)
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=config.LEARNING_RATE, weight_decay=config.WEIGHT_DECAY)

    # Create learning rate scheduler
    # Count optimizer steps (not batch steps) to avoid 8× too-slow warmup
    optimizer_steps_per_epoch = len(train_loader) // config.GRADIENT_ACCUMULATION_STEPS
    num_training_steps = optimizer_steps_per_epoch * config.EPOCHS
    scheduler = create_lr_scheduler(optimizer, num_training_steps)

    # Initialize mixed precision training
    scaler = None
    if config.USE_MIXED_PRECISION:
        scaler = GradScaler()
        print("Mixed precision training enabled")

    # Dynamic batch size adjustment
    def adjust_batch_size_if_needed():
        """Automatically adjust batch size if GPU utilization is too low"""
        if torch.cuda.is_available():
            memory_allocated = torch.cuda.memory_allocated() / 1e9
            memory_total = torch.cuda.get_device_properties(0).total_memory / 1e9
            utilization = (memory_allocated / memory_total) * 100
            
            if utilization < 30 and memory_total > 40:  # For 80GB A100
                print(f"🔄 Auto-adjusting batch size for better GPU utilization...")
                print(f"Current utilization: {utilization:.1f}%")
                print(f"Available memory: {memory_total:.1f} GB")
                print(f"Suggesting: BATCH_SIZE = 1024 for 80GB A100")
                return True
        return False

    # GPU utilization monitoring
    def check_gpu_efficiency():
        """Check if GPU is being used efficiently and suggest improvements"""
        if torch.cuda.is_available():
            memory_allocated = torch.cuda.memory_allocated() / 1e9
            memory_total = torch.cuda.get_device_properties(0).total_memory / 1e9
            utilization = (memory_allocated / memory_total) * 100
            
            print(f"\n=== GPU Efficiency Analysis ===")
            print(f"Current GPU utilization: {utilization:.1f}%")
            print(f"Current batch size: {config.BATCH_SIZE}")
            print(f"Effective batch size: {config.BATCH_SIZE * config.GRADIENT_ACCUMULATION_STEPS}")
            print(f"Available GPU memory: {memory_total:.1f} GB")
            print(f"Used GPU memory: {memory_allocated:.1f} GB")
            
            if utilization < 30:
                print("🚨 CRITICAL: Very low GPU utilization!")
            elif utilization < 60:
                print("⚠️  WARNING: Low GPU utilization")
            elif utilization < 80:
                print("✅ Good GPU utilization")
            else:
                print("🎉 EXCELLENT GPU utilization!")
            
            print("=" * 40)

    # Training and validation functions
    def train_epoch(model, train_loader, optimizer, device, epoch, class_weights, scaler=None, scheduler=None):
        model.train()
        total_loss = 0
        correct_predictions = 0   # tracked inline — no second pass needed
        total_predictions = 0
        num_batches = len(train_loader)
        optimizer.zero_grad()

        for batch_idx, batch in enumerate(train_loader):
            try:
                # Move batch to device
                lower_ids = batch['lower_ids'].to(device, non_blocking=True)
                upper_ids = batch['upper_ids'].to(device, non_blocking=True)
                alphas    = batch['alphas'].to(device, non_blocking=True)
                attention_mask = batch['attention_mask'].to(device, non_blocking=True)
                labels = batch['label'].to(device, non_blocking=True).long()

                # Forward pass with mixed precision
                if config.USE_MIXED_PRECISION and scaler is not None:
                    with autocast():
                        outputs = model(lower_ids=lower_ids, upper_ids=upper_ids, alphas=alphas, attention_mask=attention_mask)
                        logits = outputs
                        loss_fct = torch.nn.CrossEntropyLoss(weight=class_weights)
                        loss = loss_fct(logits.view(-1, logits.size(-1)), labels.view(-1))
                        loss = loss / config.GRADIENT_ACCUMULATION_STEPS

                    # Inline accuracy tracking (detached, no grad)
                    with torch.no_grad():
                        preds = torch.argmax(logits.detach(), dim=1)
                        correct_predictions += (preds == labels).sum().item()
                        total_predictions += labels.size(0)

                    scaler.scale(loss).backward()

                    if (batch_idx + 1) % config.GRADIENT_ACCUMULATION_STEPS == 0:
                        if config.GRADIENT_CLIPPING > 0:
                            scaler.unscale_(optimizer)
                            torch.nn.utils.clip_grad_norm_(model.parameters(), config.GRADIENT_CLIPPING)
                        scaler.step(optimizer)
                        scaler.update()
                        optimizer.zero_grad()
                        if scheduler is not None:
                            scheduler.step()
                else:
                    outputs = model(lower_ids=lower_ids, upper_ids=upper_ids, alphas=alphas, attention_mask=attention_mask)
                    logits = outputs
                    loss_fct = torch.nn.CrossEntropyLoss(weight=class_weights)
                    loss = loss_fct(logits.view(-1, logits.size(-1)), labels.view(-1))

                    # Inline accuracy tracking
                    with torch.no_grad():
                        preds = torch.argmax(logits.detach(), dim=1)
                        correct_predictions += (preds == labels).sum().item()
                        total_predictions += labels.size(0)

                    optimizer.zero_grad()
                    loss.backward()
                    if config.GRADIENT_CLIPPING > 0:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), config.GRADIENT_CLIPPING)
                    optimizer.step()
                    if scheduler is not None:
                        scheduler.step()

                if loss is not None:
                    total_loss += loss.item() * config.GRADIENT_ACCUMULATION_STEPS
                else:
                    print(f"Warning: Loss is None at batch {batch_idx}")
                    continue

                del lower_ids, upper_ids, alphas, attention_mask, labels, outputs, loss

                if batch_idx % 50 == 0:
                    import gc
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

                if (batch_idx + 1) % config.LOG_INTERVAL == 0:
                    progress = (batch_idx + 1) / num_batches * 100
                    avg_loss = total_loss / (batch_idx + 1)
                    current_lr = optimizer.param_groups[0]['lr']
                    print(f"  Epoch {epoch} Train: {progress:.0f}%, Loss: {avg_loss:.4f}, LR: {current_lr:.2e}")
                    if torch.cuda.is_available():
                        memory_allocated = torch.cuda.memory_allocated() / 1e9
                        memory_total = torch.cuda.get_device_properties(0).total_memory / 1e9
                        utilization = (memory_allocated / memory_total) * 100
                        print(f"  GPU Utilization: {utilization:.1f}%")

            except RuntimeError as e:
                if "out of memory" in str(e).lower():
                    print(f"OOM Error in training batch {batch_idx}: {e}")
                    continue
                else:
                    print(f"Runtime error in training batch {batch_idx}: {e}")
                    continue
            except Exception as e:
                print(f"Error in training batch {batch_idx}: {e}")
                continue

        avg_loss = total_loss / len(train_loader) if len(train_loader) > 0 else float('inf')
        train_accuracy = correct_predictions / total_predictions if total_predictions > 0 else 0.0
        
        return avg_loss, train_accuracy

    def validate_epoch(model, val_loader, device, epoch, class_weights):
        model.eval()
        total_loss = 0
        num_batches = len(val_loader)
        correct_predictions = 0
        total_predictions = 0
        all_true_labels = []
        all_pred_labels = []
        
        with torch.no_grad():
            for batch_idx, batch in enumerate(val_loader):
                try:
                    lower_ids = batch['lower_ids'].to(device, non_blocking=True)
                    upper_ids = batch['upper_ids'].to(device, non_blocking=True)
                    alphas    = batch['alphas'].to(device, non_blocking=True)
                    attention_mask = batch['attention_mask'].to(device, non_blocking=True)
                    labels = batch['label'].to(device, non_blocking=True).long()  # Convert to long for loss calculation

                    # Debug: Print data types for first validation batch
                    if batch_idx == 0:
                        print(f"Debug - Val Lower IDs dtype: {lower_ids.dtype}")
                        print(f"Debug - Val Labels dtype: {labels.dtype}")
                        print(f"Debug - Val Labels shape: {labels.shape}")
                        print(f"Debug - Val Labels unique values: {torch.unique(labels)}")

                    # Calculate loss manually since we're not passing labels to model
                    if config.USE_MIXED_PRECISION:
                        with autocast():
                            outputs = model(lower_ids=lower_ids, upper_ids=upper_ids, alphas=alphas, attention_mask=attention_mask)
                            logits = outputs

                            # Calculate loss manually using CrossEntropyLoss with class weights
                            loss_fct = torch.nn.CrossEntropyLoss(weight=class_weights)
                            loss = loss_fct(logits.view(-1, logits.size(-1)), labels.view(-1))
                    else:
                        outputs = model(lower_ids=lower_ids, upper_ids=upper_ids, alphas=alphas, attention_mask=attention_mask)
                        logits = outputs

                        # Calculate loss manually using CrossEntropyLoss with class weights
                        loss_fct = torch.nn.CrossEntropyLoss(weight=class_weights)
                        loss = loss_fct(logits.view(-1, logits.size(-1)), labels.view(-1))

                    # Ensure loss is not None before calling .item()
                    if loss is not None:
                        total_loss += loss.item()
                    else:
                        print(f"Warning: Loss is None at batch {batch_idx}")
                        continue

                    # Calculate accuracy
                    preds = torch.argmax(logits, dim=1)
                    correct_predictions += (preds == labels).sum().item()
                    total_predictions += labels.size(0)
                    all_true_labels.extend(labels.cpu().numpy().tolist())
                    all_pred_labels.extend(preds.cpu().numpy().tolist())

                    # Clear variables after each batch - OPTIMIZED MEMORY MANAGEMENT
                    del lower_ids, upper_ids, alphas, attention_mask, labels, outputs, logits, preds

                    # Force garbage collection less frequently to reduce overhead
                    if batch_idx % 100 == 0:  # Reduced from 20 to 100
                        import gc
                        gc.collect()
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()

                    # Minimal progress tracking
                    if (batch_idx + 1) % 200 == 0:
                        progress = (batch_idx + 1) / num_batches * 100
                        avg_loss = total_loss / (batch_idx + 1)
                        print(f"  Epoch {epoch} Val: {progress:.0f}%, Loss: {avg_loss:.4f}")

                        # Monitor GPU usage during validation
                        if torch.cuda.is_available():
                            memory_allocated = torch.cuda.memory_allocated() / 1e9
                            memory_total = torch.cuda.get_device_properties(0).total_memory / 1e9
                            utilization = (memory_allocated / memory_total) * 100
                            print(f"  GPU Utilization: {utilization:.1f}%")

                except RuntimeError as e:
                    if "out of memory" in str(e).lower():
                        print(f"OOM Error in validation batch {batch_idx}: {e}")
                        print(f"Current batch size: {config.VAL_BATCH_SIZE}")
                        print(f"Sequence length: {batch['lower_ids'].shape[1] if 'lower_ids' in batch else 'Unknown'}")
                        print("SUGGESTION: Reduce VAL_BATCH_SIZE")
                        continue
                    else:
                        print(f"Runtime error in validation batch {batch_idx}: {e}")
                        continue
                except Exception as e:
                    print(f"Error in validation batch {batch_idx}: {e}")
                    print(f"Batch keys: {batch.keys()}")
                    print(f"Lower IDs shape: {batch['lower_ids'].shape if 'lower_ids' in batch else 'Not found'}")
                    print(f"Labels shape: {batch['label'].shape if 'label' in batch else 'Not found'}")

                    # Additional debugging for tensor shape issues
                    if 'lower_ids' in batch and 'label' in batch:
                        print(f"Lower IDs dtype: {batch['lower_ids'].dtype}")
                        print(f"Labels dtype: {batch['label'].dtype}")
                        print(f"Labels unique values: {torch.unique(batch['label'])}")

                    continue
        
        accuracy = correct_predictions / total_predictions if total_predictions > 0 else 0.0
        avg_loss = total_loss / len(val_loader) if len(val_loader) > 0 else float('inf')
        bal_acc = balanced_accuracy_score(all_true_labels, all_pred_labels) if all_true_labels else 0.0
        return avg_loss, accuracy, bal_acc

    # Training loop with best model saving and early stopping
    best_val_loss = float('inf')
    best_val_bal_acc = 0.0   # ← primary early-stopping metric for imbalanced BCCC
    best_model_state = None
    patience_counter = 0
    early_stopping_patience = config.EARLY_STOPPING_PATIENCE

    # ---- Resumability (this-session addition, per explicit instruction:
    # "make training safely resumable from a last-epoch checkpoint without
    # changing the best-validation checkpoint"). Stored at a job-ID-
    # INDEPENDENT path (sibling to models/job_<id>/) so a resubmission of
    # this same array task under a NEW SLURM_JOB_ID still finds it. This
    # never writes to or reads from best_model_checkpoint.pt -- that file's
    # val-BA-driven selection logic is completely untouched.
    _resume_dir = os.path.join(os.path.dirname(config.MODEL_SAVE_DIR), "resume_state")
    _resume_path = os.path.join(_resume_dir, "latest_checkpoint.pt")
    _start_epoch = 0
    if os.path.exists(_resume_path):
        print(f"[resume] found {_resume_path}, resuming...")
        _resume_ckpt = torch.load(_resume_path, map_location=device, weights_only=False)
        model.load_state_dict(_resume_ckpt["model_state_dict"])
        optimizer.load_state_dict(_resume_ckpt["optimizer_state_dict"])
        if _resume_ckpt.get("scheduler_state_dict") is not None and scheduler is not None:
            scheduler.load_state_dict(_resume_ckpt["scheduler_state_dict"])
        _start_epoch = _resume_ckpt["epoch"]  # epoch already completed -> resume at next
        best_val_loss = _resume_ckpt["best_val_loss"]
        best_val_bal_acc = _resume_ckpt["best_val_bal_acc"]
        patience_counter = _resume_ckpt["patience_counter"]
        print(f"[resume] resuming from epoch {_start_epoch}, "
              f"best_val_loss={best_val_loss:.4f}, best_val_bal_acc={best_val_bal_acc:.4f}, "
              f"patience_counter={patience_counter}")


    print("Starting training...")
    print(f"Training configuration: {config.TRAINABLE_LAYERS if config.LAYER_WISE_TRAINING else 'All layers'}")
    
    # Print training configuration details
    print(f"\n" + "="*60)
    print("TRAINING CONFIGURATION")
    print("="*60)
    print(f"Training Batch Size: {config.BATCH_SIZE}")
    if config.VAL_RATIO > 0.0:
        print(f"Validation Batch Size: {config.VAL_BATCH_SIZE}")
    else:
        print("Validation: DISABLED (VAL_RATIO = 0)")
    print(f"Inference Batch Size: {config.INFERENCE_BATCH_SIZE}")
    print(f"Number of Workers: {config.NUM_WORKERS}")
    print(f"Gradient Accumulation Steps: {config.GRADIENT_ACCUMULATION_STEPS}")
    print(f"Effective Batch Size: {config.BATCH_SIZE * config.GRADIENT_ACCUMULATION_STEPS}")
    print(f"Total Epochs: {config.EPOCHS}")
    print(f"Learning Rate: {config.LEARNING_RATE}")
    print(f"Mixed Precision: {'Enabled' if config.USE_MIXED_PRECISION else 'Disabled'}")
    print("="*60)
    
    # Check initial GPU efficiency
    check_gpu_efficiency()
    
    # Initialize training history
    training_history = {
        'train_loss': [],
        'train_accuracy': [],
        'val_loss': [],
        'val_accuracy': []
    }
    
    for epoch in range(_start_epoch, config.EPOCHS):
        # Training phase
        train_loss, train_accuracy = train_epoch(model, train_loader, optimizer, device, epoch, class_weights, scaler, scheduler)
        
        # Store training metrics
        training_history['train_loss'].append(train_loss)
        training_history['train_accuracy'].append(train_accuracy)
        
        # Validation phase (only if validation is enabled)
        if config.VAL_RATIO > 0.0 and val_loader is not None:
            val_loss, val_accuracy, val_bal_acc = validate_epoch(model, val_loader, device, epoch, class_weights)
            training_history['val_loss'].append(val_loss)
            training_history['val_accuracy'].append(val_accuracy)
            print(f"Epoch {epoch+1}/{config.EPOCHS}: Train={train_loss:.4f}, Train Acc={train_accuracy:.4f}, "
                  f"Val={val_loss:.4f}, Val Acc={val_accuracy:.4f}, Val BalAcc={val_bal_acc:.4f}")

            # Save best model based on val balanced_accuracy (more reliable than val_loss for imbalanced classes)
            if val_bal_acc > best_val_bal_acc:
                best_val_bal_acc = val_bal_acc
                best_val_loss = val_loss
                best_model_state = model.state_dict().copy()
                patience_counter = 0
                print(f"  *** New best balanced_accuracy: {best_val_bal_acc:.4f} ***")

                # Save the best model
                best_model_dir = os.path.join(config.MODEL_SAVE_DIR, "distilbert_ddos_best")
                os.makedirs(best_model_dir, exist_ok=True)
                torch.save(model.state_dict(), os.path.join(best_model_dir, "pytorch_model.bin"))
                torch.save({
                    'epoch': epoch + 1,
                    'model_state_dict': best_model_state,
                    'optimizer_state_dict': optimizer.state_dict(),
                    'train_loss': train_loss,
                    'val_loss': val_loss,
                    'best_val_loss': best_val_loss,
                    'best_val_bal_acc': best_val_bal_acc,
                    'num_classes': num_classes,
                    'training_config': {
                        'layer_wise_training': config.LAYER_WISE_TRAINING,
                        'trainable_layers': config.TRAINABLE_LAYERS
                    }
                }, os.path.join(config.MODEL_SAVE_DIR, "best_model_checkpoint.pt"))

                # Provenance record for the BCCC loader repair (this-session
                # audit finding) -- written alongside every new-best
                # checkpoint so it always matches the currently-saved best.
                try:
                    import hashlib, json as _json
                    def _sha256(p):
                        h = hashlib.sha256()
                        with open(p, "rb") as _f:
                            for block in iter(lambda: _f.read(1 << 20), b""):
                                h.update(block)
                        return h.hexdigest()
                    _src_dir = os.path.dirname(os.path.abspath(__file__))
                    _meta = {
                        "selection_metric": "val_balanced_accuracy",
                        "best_val_balanced_accuracy": best_val_bal_acc,
                        "best_epoch": epoch + 1,
                        "detector": "TinySEED (TinyBERT+SE)",
                        "backbone": config.MODEL_NAME,
                        "huggingface_revision_pinned": "8b6152f3be8ab89055dea2d040cebb9591d97ef6",
                        "tinyseed_repo": "https://github.com/TinySEED-lab/TinySEED-TinyBERT",
                        "tinyseed_repo_commit": "97786c9a6509c150a019b307b26b9468b17f7585",
                        "bccc_config_note": "LongSeqtext_BCCC_TinyBERTSE used as our pre-registered "
                            "standardized 6L+SE TinySEED configuration (matches the "
                            "TinyBERT_General_6L_768D backbone used for APA/SDN/CIC/CRC); "
                            "NOT asserted to be an exact reproduction of the authors' "
                            "reported BCCC result.",
                        "upstream_defect": "DistilBertConfig-based loader forced a BERT-architecture "
                            "checkpoint into a DistilBERT-shaped skeleton, silently discarding all "
                            "pretrained transformer-layer weights (ignore_mismatched_sizes=True). "
                            "Verified via direct tensor comparison against a freshly-loaded reference.",
                        "repair_applied": "Load via plain AutoModel.from_pretrained(name, revision=...), "
                            "then expand ONLY backbone.embeddings.position_embeddings in place "
                            "(512->1400, rows 0-511 copied exactly, rows 512-1399 via position%512). "
                            "See PROVENANCE_BCCC_REPAIR.md.",
                        "original_se_distilbert_sha256": "2fde51ccf2294ff2a080dd91f79fab070bb7add89e858553ffbbddcae326ecf6",
                        "patched_se_distilbert_sha256": _sha256(os.path.join(_src_dir, "se_distilbert.py")),
                        "max_seq_len": config.MAX_SEQ_LEN,
                        "use_feature_selection": config.USE_FEATURE_SELECTION,
                    }
                    with open(os.path.join(config.MODEL_SAVE_DIR, "model_meta.json"), "w") as _f:
                        _json.dump(_meta, _f, indent=2)
                except Exception as _e:
                    print(f"  WARNING: failed to write model_meta.json: {_e}")
            else:
                patience_counter += 1
                print(f"  No improvement in bal_acc ({patience_counter}/{early_stopping_patience})")

            # Early stopping
            if patience_counter >= early_stopping_patience:
                print(f"Early stopping after {epoch+1} epochs")
                break
        else:
            # No validation - just save checkpoint every epoch
            print(f"Epoch {epoch+1}/{config.EPOCHS}: Train Loss: {train_loss:.4f}, Train Acc: {train_accuracy:.4f}")
            
            # Save model checkpoint every epoch
            epoch_model_dir = os.path.join(config.MODEL_SAVE_DIR, f"distilbert_ddos_epoch_{epoch+1}")
            os.makedirs(epoch_model_dir, exist_ok=True)
            torch.save(model.state_dict(), os.path.join(epoch_model_dir, "pytorch_model.bin"))
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'train_loss': train_loss,
                'num_classes': num_classes,
                'training_config': {
                    'layer_wise_training': config.LAYER_WISE_TRAINING,
                    'trainable_layers': config.TRAINABLE_LAYERS
                }
            }, os.path.join(config.MODEL_SAVE_DIR, f"epoch_{epoch+1}_checkpoint.pt"))
        
        # Print GPU stats every epoch

        # ---- Save resumable latest-state (every epoch, does not affect
        # best_model_checkpoint.pt selection). ----
        try:
            os.makedirs(_resume_dir, exist_ok=True)
            torch.save({
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
                "best_val_loss": best_val_loss,
                "best_val_bal_acc": best_val_bal_acc,
                "patience_counter": patience_counter,
            }, _resume_path + ".tmp")
            os.replace(_resume_path + ".tmp", _resume_path)  # atomic
        except Exception as _e:
            print(f"[resume] WARNING: failed to save resume state: {_e}")

        print_gpu_stats()

    # Print epoch-by-epoch summary
    print("\n" + "="*80)
    print("EPOCH-BY-EPOCH TRAINING SUMMARY")
    print("="*80)
    
    if config.VAL_RATIO > 0.0:
        print(f"{'Epoch':<6} {'Train Loss':<12} {'Train Acc':<12} {'Val Loss':<12} {'Val Acc':<12}")
        print("-" * 80)
        
        for i in range(len(training_history['train_loss'])):
            epoch = i + 1
            train_loss = training_history['train_loss'][i]
            train_acc = training_history['train_accuracy'][i]
            val_loss = training_history['val_loss'][i]
            val_acc = training_history['val_accuracy'][i]
            
            print(f"{epoch:<6} {train_loss:<12.4f} {train_acc:<12.4f} {val_loss:<12.4f} {val_acc:<12.4f}")
    else:
        print(f"{'Epoch':<6} {'Train Loss':<12} {'Train Acc':<12}")
        print("-" * 40)
        
        for i in range(len(training_history['train_loss'])):
            epoch = i + 1
            train_loss = training_history['train_loss'][i]
            train_acc = training_history['train_accuracy'][i]
            
            print(f"{epoch:<6} {train_loss:<12.4f} {train_acc:<12.4f}")
    
    print("="*80)

    # Save final model
    final_model_dir = os.path.join(config.MODEL_SAVE_DIR, "distilbert_ddos_final")
    os.makedirs(final_model_dir, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(final_model_dir, "pytorch_model.bin"))

    if config.VAL_RATIO == 0.0:
        best_epoch_checkpoint = None
        best_train_loss = float('inf')
        for epoch_idx in range(1, len(training_history.get('train_loss', [])) + 1):
            checkpoint_path = os.path.join(config.MODEL_SAVE_DIR, f"epoch_{epoch_idx}_checkpoint.pt")
            if not os.path.exists(checkpoint_path):
                continue
            checkpoint = torch.load(checkpoint_path, map_location='cpu')
            train_loss_value = float(checkpoint.get('train_loss', float('inf')))
            if train_loss_value < best_train_loss:
                best_train_loss = train_loss_value
                best_epoch_checkpoint = checkpoint

        if best_epoch_checkpoint is not None:
            best_model_dir = os.path.join(config.MODEL_SAVE_DIR, "distilbert_ddos_best")
            os.makedirs(best_model_dir, exist_ok=True)
            best_epoch_checkpoint['selection_metric'] = 'train_loss'
            best_epoch_checkpoint['best_train_loss'] = best_train_loss
            torch.save(best_epoch_checkpoint['model_state_dict'], os.path.join(best_model_dir, "pytorch_model.bin"))
            torch.save(best_epoch_checkpoint, os.path.join(config.MODEL_SAVE_DIR, "best_model_checkpoint.pt"))
            print(f"Best full-0.7 training checkpoint saved from epoch {best_epoch_checkpoint.get('epoch')} with train loss {best_train_loss:.4f}")
    
    # Record training end time and calculate duration
    training_end_time = time.time()
    training_duration_hours = (training_end_time - training_start_time) / 3600
    
    if config.VAL_RATIO > 0.0:
        print(f"Training completed. Best validation loss: {best_val_loss:.4f}")
    else:
        print(f"Training completed.")
    print(f"Total training time: {training_duration_hours:.2f} hours")
    print("\n" + "="*50)
    if config.VAL_RATIO > 0.0:
        print("IMPORTANT: Use the BEST model for inference/evaluation!")
        print(f"Best model: {os.path.join(config.MODEL_SAVE_DIR, 'distilbert_ddos_best')}")
        print(f"Final model: {os.path.join(config.MODEL_SAVE_DIR, 'distilbert_ddos_final')} (backup only)")
    else:
        print("Training completed successfully!")
        print(f"Final model: {os.path.join(config.MODEL_SAVE_DIR, 'distilbert_ddos_final')}")
    print("="*50)

if __name__ == "__main__":
    main()
