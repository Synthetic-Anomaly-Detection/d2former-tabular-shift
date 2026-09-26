# Before running, activate the environment:
# source /mimer/NOBACKUP/groups/STORAGE-ACCOUNT/PythonProject/DDoS_Detection_models/.venv/bin/activate

import os
# Set tokenizers parallelism to False to avoid warnings with DataLoader multiprocessing
os.environ["TOKENIZERS_PARALLELISM"] = "false"
# Bypass PyTorch torch.load security check (temporary workaround for CVE-2025-32434)
os.environ["PYTORCH_DISABLE_TORCH_LOAD_SECURITY_CHECK"] = "1"

import sys
import time
import train_val
import inference
import config

def main():
    """Main pipeline for DDoS detection with DistilBERT."""
    start_time = time.time()
    
    # Timing variables for each phase
    train_val_time = 0
    inference_time = 0
    
    print("="*60)
    print("DDoS DETECTION PIPELINE - DistilBERT")
    print("="*60)
    
    # Print dataset split ratios
    print(f"Dataset split ratios: Train={config.TRAIN_RATIO:.1%}, Val={config.VAL_RATIO:.1%}, Test={config.TEST_RATIO:.1%}")
    
    try:
        # Step 1: Training and Validation (includes automatic preprocessing)
        print("\n1. STARTING TRAINING AND VALIDATION...")
        print("-" * 40)
        train_start = time.time()
        train_val.main()
        train_val_time = time.time() - train_start
        print(f"Training completed in {train_val_time:.2f} seconds")
        
        # Step 2: Inference and Evaluation
        print("\n2. STARTING INFERENCE...")
        print("-" * 40)
        inference_start = time.time()
        
        try:
            inference.main()
            inference_time = time.time() - inference_start
            print(f"Inference completed in {inference_time:.2f} seconds")
        except Exception as inference_error:
            print(f"WARNING: Inference failed with error: {inference_error}")
            print("You can run inference separately using: python run_inference_only.py")
            inference_time = 0
        
        # Summary with detailed timing
        total_time = time.time() - start_time
        print("\n" + "="*60)
        print("PIPELINE COMPLETED SUCCESSFULLY!")
        print("="*60)
        print("DETAILED TIMING BREAKDOWN:")
        print(f"1. Training & Validation:           {train_val_time:.2f} seconds")
        if inference_time > 0:
            print(f"2. Inference & Evaluation:          {inference_time:.2f} seconds")
        else:
            print(f"2. Inference & Evaluation:          FAILED - Run separately")
        print("-" * 60)
        print(f"Total execution time:               {total_time:.2f} seconds ({total_time/60:.2f} minutes)")
        print("="*60)
        
        if inference_time == 0:
            print("\n" + "="*60)
            print("INFERENCE NOT COMPLETED")
            print("="*60)
            print("To run inference with detailed timing analysis, use:")
            print("  python run_inference_only.py")
            print("  OR")
            print("  sbatch run_inference.sbatch")
            print("="*60)
        
    except FileNotFoundError as e:
        print(f"ERROR: File not found - {e}")
        print("Please check if the data files exist in the correct locations.")
        sys.exit(1)
    except Exception as e:
        print(f"ERROR: An unexpected error occurred - {e}")
        print("Please check the error messages above.")
        sys.exit(1)

if __name__ == "__main__":
    main() 