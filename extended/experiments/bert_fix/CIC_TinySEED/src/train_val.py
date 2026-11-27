import torch
from torch.utils.data import DataLoader
from transformers.optimization import get_cosine_schedule_with_warmup, get_linear_schedule_with_warmup
from preprocess_tokenize import TokenizedDataset
import config
import os
import time
import numpy as np
from sklearn.metrics import confusion_matrix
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

def generate_confusion_matrix(model, data_loader, device, num_classes):
    """Generate confusion matrix for the given model and data loader."""
    model.eval()
    all_predictions = []
    all_labels = []
    
    with torch.no_grad():
        for batch in data_loader:
            lower_ids = batch['lower_ids'].to(device, non_blocking=True)
            upper_ids = batch['upper_ids'].to(device, non_blocking=True)
            alphas    = batch['alphas'].to(device, non_blocking=True)
            attention_mask = batch['attention_mask'].to(device, non_blocking=True)
            labels = batch['label'].to(device, non_blocking=True)

            # Forward pass
            if config.USE_MIXED_PRECISION:
                with autocast():
                    outputs = model(lower_ids=lower_ids, upper_ids=upper_ids, alphas=alphas, attention_mask=attention_mask)
                    logits = outputs
            else:
                outputs = model(lower_ids=lower_ids, upper_ids=upper_ids, alphas=alphas, attention_mask=attention_mask)
                logits = outputs
            
            # Get predictions
            preds = torch.argmax(logits, dim=1)
            
            all_predictions.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    # Generate confusion matrix
    conf_matrix = confusion_matrix(all_labels, all_predictions)
    return conf_matrix, all_labels, all_predictions

def print_confusion_matrix(conf_matrix, class_names=None):
    """Print confusion matrix in a formatted way."""
    if class_names is None:
        num_classes = conf_matrix.shape[0]
        class_names = [f"Class_{i}.0" for i in range(num_classes)]
    
    print("\n" + "="*60)
    print("CONFUSION MATRIX")
    print("="*60)
    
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
    print("="*60)

def main():
    """Main training and validation function for DDoS detection with layer-wise training support."""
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
    num_training_steps = len(train_loader) * config.EPOCHS #train_loader is the number of batches in one epoch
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
    def train_epoch(model, train_loader, optimizer, device, epoch, scaler=None, scheduler=None):
        model.train()
        total_loss = 0
        correct_predictions = 0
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
                labels = batch['label'].to(device, non_blocking=True).long()  # Convert to long for loss calculation

                # Debug: Print data types for first batch
                if batch_idx == 0:
                    print(f"Debug - Lower IDs dtype: {lower_ids.dtype}")
                    print(f"Debug - Labels dtype: {labels.dtype}")
                    print(f"Debug - Labels shape: {labels.shape}")
                    print(f"Debug - Labels unique values: {torch.unique(labels)}")

                # Forward pass with mixed precision
                if config.USE_MIXED_PRECISION and scaler is not None:
                    with autocast():
                        outputs = model(lower_ids=lower_ids, upper_ids=upper_ids, alphas=alphas, attention_mask=attention_mask)
                        logits = outputs

                        # Calculate loss manually using CrossEntropyLoss
                        loss_fct = torch.nn.CrossEntropyLoss()
                        loss = loss_fct(logits.view(-1, logits.size(-1)), labels.view(-1))
                        loss = loss / config.GRADIENT_ACCUMULATION_STEPS

                    # Backpropagate with mixed precision
                    scaler.scale(loss).backward()

                    if (batch_idx + 1) % config.GRADIENT_ACCUMULATION_STEPS == 0:
                        # Gradient clipping
                        if config.GRADIENT_CLIPPING > 0:
                            scaler.unscale_(optimizer)
                            torch.nn.utils.clip_grad_norm_(model.parameters(), config.GRADIENT_CLIPPING)

                        scaler.step(optimizer)
                        scaler.update()
                        optimizer.zero_grad()

                        # Step the scheduler
                        if scheduler is not None:
                            scheduler.step() #update the learning rate
                else:
                    # Standard training
                    outputs = model(lower_ids=lower_ids, upper_ids=upper_ids, alphas=alphas, attention_mask=attention_mask)
                    logits = outputs

                    # Calculate loss manually using CrossEntropyLoss
                    loss_fct = torch.nn.CrossEntropyLoss()
                    loss = loss_fct(logits.view(-1, logits.size(-1)), labels.view(-1))

                    # Backpropagate
                    optimizer.zero_grad()
                    loss.backward()

                    # Gradient clipping
                    if config.GRADIENT_CLIPPING > 0:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), config.GRADIENT_CLIPPING)

                    optimizer.step()

                    # Step the scheduler
                    if scheduler is not None:
                        scheduler.step()

                # Calculate accuracy for this batch
                preds = torch.argmax(logits, dim=1)
                correct_predictions += (preds == labels).sum().item()
                total_predictions += labels.size(0)

                # Ensure loss is not None before calling .item()
                if loss is not None:
                    total_loss += loss.item() * config.GRADIENT_ACCUMULATION_STEPS
                else:
                    print(f"Warning: Loss is None at batch {batch_idx}")
                    continue

                # Clear variables after each batch - OPTIMIZED MEMORY MANAGEMENT
                del lower_ids, upper_ids, alphas, attention_mask, labels, outputs, logits, preds, loss

                # Force garbage collection less frequently to reduce overhead
                if batch_idx % 50 == 0:  # Reduced from 10 to 50
                    import gc
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

                # Enhanced progress tracking with accuracy
                if (batch_idx + 1) % config.LOG_INTERVAL == 0:
                    progress = (batch_idx + 1) / num_batches * 100
                    avg_loss = total_loss / (batch_idx + 1)
                    current_accuracy = correct_predictions / total_predictions if total_predictions > 0 else 0.0
                    current_lr = optimizer.param_groups[0]['lr']
                    print(f"  Epoch {epoch} Train: {progress:.0f}%, Loss: {avg_loss:.4f}, Acc: {current_accuracy:.4f}, LR: {current_lr:.2e}")

                    # Monitor GPU usage
                    if torch.cuda.is_available():
                        memory_allocated = torch.cuda.memory_allocated() / 1e9
                        memory_total = torch.cuda.get_device_properties(0).total_memory / 1e9
                        utilization = (memory_allocated / memory_total) * 100
                        print(f"  GPU Utilization: {utilization:.1f}%")

            except RuntimeError as e:
                if "out of memory" in str(e).lower():
                    print(f"OOM Error in training batch {batch_idx}: {e}")
                    print(f"Current batch size: {config.BATCH_SIZE}")
                    print(f"Sequence length: {batch['lower_ids'].shape[1] if 'lower_ids' in batch else 'Unknown'}")
                    print("SUGGESTION: Reduce BATCH_SIZE or increase GRADIENT_ACCUMULATION_STEPS")
                    continue
                else:
                    print(f"Runtime error in training batch {batch_idx}: {e}")
                    continue
            except Exception as e:
                print(f"Error in training batch {batch_idx}: {e}")
                print(f"Batch keys: {batch.keys()}")
                print(f"Lower IDs shape: {batch['lower_ids'].shape if 'lower_ids' in batch else 'Not found'}")
                print(f"Labels shape: {batch['label'].shape if 'label' in batch else 'Not found'}")

                # Additional debugging for tensor shape issues
                if 'lower_ids' in batch and 'label' in batch:
                    print(f"Lower IDs dtype: {batch['lower_ids'].dtype}")
                    print(f"Labels dtype: {batch['label'].dtype}")
                    print(f"Labels unique values: {torch.unique(batch['label'])}")

                continue
        
        avg_loss = total_loss / len(train_loader) if len(train_loader) > 0 else float('inf')
        train_accuracy = correct_predictions / total_predictions if total_predictions > 0 else 0.0
        return avg_loss, train_accuracy

    def validate_epoch(model, val_loader, device, epoch):
        model.eval()
        total_loss = 0
        num_batches = len(val_loader)
        correct_predictions = 0
        total_predictions = 0
        _all_val_preds = []
        _all_val_labels = []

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

                            # Calculate loss manually using CrossEntropyLoss
                            loss_fct = torch.nn.CrossEntropyLoss()
                            loss = loss_fct(logits.view(-1, logits.size(-1)), labels.view(-1))
                    else:
                        outputs = model(lower_ids=lower_ids, upper_ids=upper_ids, alphas=alphas, attention_mask=attention_mask)
                        logits = outputs

                        # Calculate loss manually using CrossEntropyLoss
                        loss_fct = torch.nn.CrossEntropyLoss()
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
                    _all_val_preds.append(preds.detach().cpu().numpy())
                    _all_val_labels.append(labels.detach().cpu().numpy())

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
        if _all_val_preds:
            _val_preds_cat = np.concatenate(_all_val_preds)
            _val_labels_cat = np.concatenate(_all_val_labels)
            balanced_accuracy = balanced_accuracy_score(_val_labels_cat, _val_preds_cat)
        else:
            balanced_accuracy = 0.0
        return avg_loss, accuracy, balanced_accuracy

    # Training loop with best model saving and early stopping
    best_val_loss = float('inf')
    best_val_ba = -1.0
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
        best_val_ba = _resume_ckpt["best_val_ba"]
        patience_counter = _resume_ckpt["patience_counter"]
        print(f"[resume] resuming from epoch {_start_epoch}, "
              f"best_val_loss={best_val_loss:.4f}, best_val_ba={best_val_ba:.4f}, "
              f"patience_counter={patience_counter}")

    
    # Training history tracking
    training_history = {
        'train_loss': [],
        'train_accuracy': [],
        'val_loss': [],
        'val_accuracy': [],
        'val_balanced_accuracy': []
    }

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
    
    print(f"\n{'Epoch':<6} {'Train Loss':<12} {'Train Acc':<12} {'Val Loss':<12} {'Val Acc':<12} {'Status':<15}")
    print("-" * 75)
    
    
    for epoch in range(_start_epoch, config.EPOCHS):
        # Training phase
        train_loss, train_accuracy = train_epoch(model, train_loader, optimizer, device, epoch, scaler, scheduler)
        
        # Store training metrics
        training_history['train_loss'].append(train_loss)
        training_history['train_accuracy'].append(train_accuracy)
        
        # Validation phase (only if validation is enabled)
        if config.VAL_RATIO > 0.0 and val_loader is not None:
            val_loss, val_accuracy, val_ba = validate_epoch(model, val_loader, device, epoch)

            # Store validation metrics
            training_history['val_loss'].append(val_loss)
            training_history['val_accuracy'].append(val_accuracy)
            training_history['val_balanced_accuracy'].append(val_ba)
            if val_loss < best_val_loss:
                best_val_loss = val_loss  # diagnostic only

            # Print epoch summary -- status now reflects the actual selection criterion (val_ba).
            status = "New Best!" if val_ba > best_val_ba else f"No Impr ({patience_counter})"
            print(f"{epoch+1:<6} {train_loss:<12.4f} {train_accuracy:<12.4f} {val_loss:<12.4f} {val_accuracy:<12.4f} {status:<15} val_ba={val_ba:.4f}")

            # Save best model based on validation BALANCED accuracy (standardized protocol #6).
            if val_ba > best_val_ba:
                best_val_ba = val_ba
                best_model_state = model.state_dict().copy()
                patience_counter = 0

                # Save the best model
                best_model_dir = os.path.join(config.MODEL_SAVE_DIR, "distilbert_ddos_best")
                os.makedirs(best_model_dir, exist_ok=True)
                torch.save(model.state_dict(), os.path.join(best_model_dir, "pytorch_model.bin"))
                torch.save({
                    'epoch': epoch + 1,
                    'model_state_dict': best_model_state,
                    'optimizer_state_dict': optimizer.state_dict(),
                    'train_loss': train_loss,
                    'train_accuracy': train_accuracy,
                    'val_loss': val_loss,
                    'val_accuracy': val_accuracy,
                    'val_balanced_accuracy': val_ba,
                    'best_val_balanced_accuracy': best_val_ba,
                    'selection_metric': 'val_balanced_accuracy',
                    'num_classes': num_classes,
                    'training_history': training_history,
                    'training_config': {
                        'layer_wise_training': config.LAYER_WISE_TRAINING,
                        'trainable_layers': config.TRAINABLE_LAYERS
                    }
                }, os.path.join(config.MODEL_SAVE_DIR, "best_model_checkpoint.pt"))
            else:
                patience_counter += 1
            
            # Early stopping
            if patience_counter >= early_stopping_patience:
                print(f"\nEarly stopping after {epoch+1} epochs")
                break
        else:
            # No validation - just save checkpoint every epoch
            print(f"{epoch+1:<6} {train_loss:<12.4f} {train_accuracy:<12.4f} {'N/A':<12} {'N/A':<12} {'No Val':<15}")
            
            # Save model checkpoint every epoch
            epoch_model_dir = os.path.join(config.MODEL_SAVE_DIR, f"distilbert_ddos_epoch_{epoch+1}")
            os.makedirs(epoch_model_dir, exist_ok=True)
            torch.save(model.state_dict(), os.path.join(epoch_model_dir, "pytorch_model.bin"))
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'train_loss': train_loss,
                'train_accuracy': train_accuracy,
                'num_classes': num_classes,
                'training_history': training_history,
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
                "best_val_ba": best_val_ba,
                "patience_counter": patience_counter,
            }, _resume_path + ".tmp")
            os.replace(_resume_path + ".tmp", _resume_path)  # atomic
        except Exception as _e:
            print(f"[resume] WARNING: failed to save resume state: {_e}")

        print_gpu_stats()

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
    
    # Print training summary
    print("\n" + "="*80)
    print("TRAINING SUMMARY")
    print("="*80)
    
    if config.VAL_RATIO > 0.0:
        print(f"Training completed. Best validation balanced accuracy: {best_val_ba:.4f} "
              f"(val_loss at that epoch, diagnostic only: {best_val_loss:.4f})")

        # Find best epoch (by val_balanced_accuracy -- the actual selection criterion)
        best_epoch = training_history['val_balanced_accuracy'].index(max(training_history['val_balanced_accuracy'])) + 1
        best_val_acc = training_history['val_accuracy'][best_epoch - 1]
        best_train_loss = training_history['train_loss'][best_epoch - 1]
        best_train_acc = training_history['train_accuracy'][best_epoch - 1]
        
        print(f"\nBest Epoch: {best_epoch}")
        print(f"Best Training Loss: {best_train_loss:.4f}")
        print(f"Best Training Accuracy: {best_train_acc:.4f}")
        print(f"Best Validation Loss: {best_val_loss:.4f}")
        print(f"Best Validation Accuracy: {best_val_acc:.4f}")
        
        # Print final epoch metrics
        final_train_loss = training_history['train_loss'][-1]
        final_train_acc = training_history['train_accuracy'][-1]
        final_val_loss = training_history['val_loss'][-1]
        final_val_acc = training_history['val_accuracy'][-1]
        
        print(f"\nFinal Epoch: {len(training_history['train_loss'])}")
        print(f"Final Training Loss: {final_train_loss:.4f}")
        print(f"Final Training Accuracy: {final_train_acc:.4f}")
        print(f"Final Validation Loss: {final_val_loss:.4f}")
        print(f"Final Validation Accuracy: {final_val_acc:.4f}")
        
        # Print improvement summary
        train_loss_improvement = training_history['train_loss'][0] - final_train_loss
        train_acc_improvement = final_train_acc - training_history['train_accuracy'][0]
        val_loss_improvement = training_history['val_loss'][0] - final_val_loss
        val_acc_improvement = final_val_acc - training_history['val_accuracy'][0]
        
        print(f"\nImprovement Summary:")
        print(f"Training Loss Improvement: {train_loss_improvement:.4f} ({training_history['train_loss'][0]:.4f} → {final_train_loss:.4f})")
        print(f"Training Accuracy Improvement: {train_acc_improvement:.4f} ({training_history['train_accuracy'][0]:.4f} → {final_train_acc:.4f})")
        print(f"Validation Loss Improvement: {val_loss_improvement:.4f} ({training_history['val_loss'][0]:.4f} → {final_val_loss:.4f})")
        print(f"Validation Accuracy Improvement: {val_acc_improvement:.4f} ({training_history['val_accuracy'][0]:.4f} → {final_val_acc:.4f})")
        
    else:
        print(f"Training completed.")
        
        # Print final epoch metrics
        final_train_loss = training_history['train_loss'][-1]
        final_train_acc = training_history['train_accuracy'][-1]
        
        print(f"\nFinal Epoch: {len(training_history['train_loss'])}")
        print(f"Final Training Loss: {final_train_loss:.4f}")
        print(f"Final Training Accuracy: {final_train_acc:.4f}")
        
        # Print improvement summary
        train_loss_improvement = training_history['train_loss'][0] - final_train_loss
        train_acc_improvement = final_train_acc - training_history['train_accuracy'][0]
        
        print(f"\nImprovement Summary:")
        print(f"Training Loss Improvement: {train_loss_improvement:.4f} ({training_history['train_loss'][0]:.4f} → {final_train_loss:.4f})")
        print(f"Training Accuracy Improvement: {train_acc_improvement:.4f} ({training_history['train_accuracy'][0]:.4f} → {final_train_acc:.4f})")
    
    print(f"\nTotal training time: {training_duration_hours:.2f} hours")
    print("="*80)
    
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
    
    # Generate and display confusion matrix on training data
    print("\nGenerating confusion matrix on training data...")
    train_conf_matrix, train_labels, train_predictions = generate_confusion_matrix(model, train_loader, device, num_classes)
    
    # Create class names -- MUST have exactly num_classes entries to match
    # train_conf_matrix's fixed (num_classes, num_classes) shape. Deriving
    # this from set(train_data.labels) instead crashed with IndexError
    # whenever the observed label count didn't exactly equal num_classes
    # (harmless for the already-saved checkpoint -- this is diagnostic-only,
    # printed after training/checkpointing complete -- but wastes a
    # multi-hour job's exit status).
    class_names = [f"Class_{i}" for i in range(num_classes)]
    
    print_confusion_matrix(train_conf_matrix, class_names)
    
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
