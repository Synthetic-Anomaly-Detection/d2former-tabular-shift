from transformers import AutoTokenizer
import config
import os
import pickle
import re

def check_token_count():
    """Check how many tokens the first sentence uses and save output to file, including detailed token lists and comparison if truncated."""
    
    print("Starting token count analysis...")
    
    # Create output file
    output_file = "token_count_analysis.txt"
    
    with open(output_file, 'w') as f:
        # Initialize tokenizer
        print("Loading DistilBERT tokenizer...")
        tokenizer = AutoTokenizer.from_pretrained(config.TOKENIZER_NAME)
        
        # Load the first sentence from tokenized data
        print("Loading first sentence from tokenized data...")
        script_dir = os.path.dirname(os.path.abspath(__file__))
        parent_dir = os.path.dirname(script_dir)
        train_file = os.path.join(parent_dir, "tokenized_data", "train_data.pkl")
        
        if not os.path.exists(train_file):
            error_msg = "❌ ERROR: Tokenized data not found. Please run preprocessing first."
            print(error_msg)
            f.write(f"{error_msg}\n")
            f.write(f"Expected file: {train_file}\n")
            return
        
        with open(train_file, "rb") as data_file:
            train_data = pickle.load(data_file)
        
        first_sentence = train_data['texts'][0]
        
        # Print the complete first sentence
        print("Complete first sentence:")
        print(f"'{first_sentence}'")
        print(f"Length: {len(first_sentence)} characters")
        print()
        
        f.write(f"Complete first sentence: '{first_sentence}'\n")
        f.write(f"Length: {len(first_sentence)} characters\n\n")
        
        # Tokenize the sentence
        tokens = tokenizer.tokenize(first_sentence)
        token_ids = tokenizer.encode(first_sentence, add_special_tokens=True)
        
        print(f"All tokens in first sentence:")
        print(tokens)
        print(f"Token count: {len(tokens)}")
        print(f"Token ID count (with special tokens): {len(token_ids)}")
        print(f"Max sequence length: {config.MAX_SEQ_LEN}")
        
        f.write(f"All tokens in first sentence:\n{tokens}\n")
        f.write(f"Token count: {len(tokens)}\n")
        f.write(f"Token ID count (with special tokens): {len(token_ids)}\n")
        f.write(f"Max sequence length: {config.MAX_SEQ_LEN}\n\n")
        
        # Truncation check and statistics
        if len(token_ids) > config.MAX_SEQ_LEN:
            print(f"WARNING: Token count ({len(token_ids)}) exceeds max length ({config.MAX_SEQ_LEN})")
            print("Text will be truncated during training!")
            
            f.write(f"WARNING: Token count ({len(token_ids)}) exceeds max length ({config.MAX_SEQ_LEN})\n")
            f.write("Text will be truncated during training!\n")
            
            # Show truncated version
            truncated_ids = token_ids[:config.MAX_SEQ_LEN]
            truncated_text = tokenizer.decode(truncated_ids)
            truncated_tokens = tokenizer.tokenize(truncated_text)
            
            print(f"\nAll tokens in truncated sentence:")
            print(truncated_tokens)
            print(f"Truncated token count: {len(truncated_tokens)}")
            
            f.write(f"\nAll tokens in truncated sentence:\n{truncated_tokens}\n")
            f.write(f"Truncated token count: {len(truncated_tokens)}\n")
            
            # Compare tokens
            lost_tokens = tokens[len(truncated_tokens):]
            print(f"\nTokens lost due to truncation: {len(lost_tokens)}")
            print(lost_tokens)
            
            f.write(f"\nTokens lost due to truncation: {len(lost_tokens)}\n")
            f.write(f"{lost_tokens}\n")
            
            # Feature count comparison
            full_parts = first_sentence.split('[SEP]')
            truncated_parts = truncated_text.split('[SEP]')
            print(f"\nFeatures in full text: {len(full_parts)}")
            print(f"Features in truncated text: {len(truncated_parts)}")
            print(f"Features lost: {len(full_parts) - len(truncated_parts)}")
            
            f.write(f"\nFeatures in full text: {len(full_parts)}\n")
            f.write(f"Features in truncated text: {len(truncated_parts)}\n")
            f.write(f"Features lost: {len(full_parts) - len(truncated_parts)}\n")
        else:
            print("Token count is within limits.")
            f.write("Token count is within limits.\n")
            
            # Feature count
            full_parts = first_sentence.split('[SEP]')
            print(f"Features in full text: {len(full_parts)}")
            f.write(f"Features in full text: {len(full_parts)}\n")
        
    print(f"Analysis saved to: {output_file}")

if __name__ == "__main__":
    check_token_count() 