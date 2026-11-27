#!/usr/bin/env python3
"""
Simple test to verify DistilBERT can be loaded with existing code.
"""

from transformers import AutoTokenizer, AutoModelForSequenceClassification
import config
import torch

def test_distilbert():
    """Test if DistilBERT can be loaded successfully."""
    print("Testing DistilBERT loading...")
    
    try:
        # Load tokenizer
        tokenizer = AutoTokenizer.from_pretrained(config.TOKENIZER_NAME)
        print(f"✓ Tokenizer loaded: {tokenizer.vocab_size} vocabulary size")
        
        # Load model
        model = AutoModelForSequenceClassification.from_pretrained(
            config.MODEL_NAME,
            num_labels=2,
            ignore_mismatched_sizes=True
        )
        print(f"✓ Model loaded: {sum(p.numel() for p in model.parameters()):,} parameters")
        
        # Test tokenization
        sample_text = "feature_0 is 0.1234 feature_1 is 0.5678"
        inputs = tokenizer(sample_text, return_tensors='pt', max_length=config.MAX_SEQ_LEN, 
                          truncation=True, padding='max_length')
        print(f"✓ Tokenization works: {inputs['input_ids'].shape}")
        
        # Test inference - Fixed evaluation
        model.eval()  # Set to evaluation mode
        with torch.no_grad():  # Disable gradient computation
            outputs = model(**inputs)
            print(f"✓ Inference works: {outputs.logits.shape}")
            print(f"✓ Output logits: {outputs.logits}")
        
        print("DistilBERT is ready to use!")
        return True
        
    except Exception as e:
        print(f"✗ Error: {str(e)}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    test_distilbert() 