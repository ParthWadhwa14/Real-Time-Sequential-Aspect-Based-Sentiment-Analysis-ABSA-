# import pandas as pd
# import numpy as np
# import torch
# import pickle
# import os

# class ABSAVocabulary:
#     def __init__(self):
#         # 0 is strictly for padding, 1 is for unknown words
#         self.word2idx = {"<PAD>": 0, "<UNK>": 1}
#         self.idx2word = {0: "<PAD>", 1: "<UNK>"}
#         self.vocab_size = 2

#     def build_vocab(self, texts, aspects):
#         """Creates a unique integer ID for every word in the dataset."""
#         print("Building vocabulary...")
#         for text in texts:
#             for word in str(text).lower().split():
#                 if word not in self.word2idx:
#                     self.word2idx[word] = self.vocab_size
#                     self.idx2word[self.vocab_size] = word
#                     self.vocab_size += 1
                    
#         for aspect in aspects:
#             for word in str(aspect).lower().split():
#                 if word not in self.word2idx:
#                     self.word2idx[word] = self.vocab_size
#                     self.idx2word[self.vocab_size] = word
#                     self.vocab_size += 1
#         print(f"✅ Vocabulary built! Total unique words: {self.vocab_size}")

#     def text_to_sequence(self, text, max_len=50):
#         """Converts a string into a list of integers, padded to max_len."""
#         seq = [self.word2idx.get(word, self.word2idx["<UNK>"]) for word in str(text).lower().split()]
        
#         # Pad with 0s if too short, truncate if too long
#         if len(seq) < max_len:
#             seq = seq + [self.word2idx["<PAD>"]] * (max_len - len(seq))
#         else:
#             seq = seq[:max_len]
#         return seq

# def load_glove_embeddings(glove_path, word2idx, embedding_dim=100):
#     """Maps Stanford's GloVe vectors to our custom vocabulary."""
#     print(f"Loading GloVe embeddings from {glove_path}...")
    
#     # Initialize a matrix of zeros. Shape: (Vocab Size, 100)
#     embedding_matrix = np.zeros((len(word2idx), embedding_dim))
    
#     # Track how many words we successfully match
#     matched_words = 0
    
#     with open(glove_path, 'r', encoding='utf-8') as f:
#         for line in f:
#             values = line.split()
#             word = values[0]
            
#             # If the GloVe word exists in our dataset, grab its vector
#             if word in word2idx:
#                 idx = word2idx[word]
#                 vector = np.asarray(values[1:], dtype='float32')
#                 embedding_matrix[idx] = vector
#                 matched_words += 1
                
#     print(f"✅ Matched {matched_words} out of {len(word2idx)} words with GloVe vectors.")
#     return torch.tensor(embedding_matrix, dtype=torch.float32)

# if __name__ == "__main__":
#     # 1. Load the master dataset from Phase 1
#     df = pd.read_csv('data/master_mabsa_english_train.csv')
    
#     # 2. Initialize and build the vocabulary
#     vocab = ABSAVocabulary()
#     vocab.build_vocab(df['text'], df['aspect'])
    
#     # 3. Convert all text and aspects into integer sequences
#     # We use max_len=50 for sentences, and max_len=5 for aspects (usually 1-3 words)
#     print("Tokenizing text and aspects...")
#     df['text_seq'] = df['text'].apply(lambda x: vocab.text_to_sequence(x, max_len=50))
#     df['aspect_seq'] = df['aspect'].apply(lambda x: vocab.text_to_sequence(x, max_len=5))
    
#     # 4. Convert sentiments into numeric labels (Positive=1, Negative=0)
#     df['label'] = df['sentiment'].apply(lambda x: 1 if x == 'positive' else 0)
    
#     # 5. Build the Embedding Matrix
#     glove_path = 'data/glove/glove.6B.100d.txt'
#     embedding_matrix = load_glove_embeddings(glove_path, vocab.word2idx)
    
#     # 6. Save everything as optimized binary files for Phase 3
#     print("Saving processed artifacts...")
#     os.makedirs('artifacts', exist_ok=True)
    
#     # Save the dataframe with sequences
#     df.to_pickle('artifacts/processed_data.pkl')
#     # Save the embedding matrix
#     torch.save(embedding_matrix, 'artifacts/embedding_matrix.pt')
#     # Save the vocabulary dictionary (Crucial for later deployment!)
#     with open('artifacts/vocab.pkl', 'wb') as f:
#         pickle.dump(vocab, f)
        
#     print("🚀 Phase 2 Complete! Data is strictly mathematical and ready for PyTorch.")

import pandas as pd
import ast
import os

def load_mabsa_data(file_path):
    """Parses a single M-ABSA flat-text file."""
    parsed_data = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            if '####' not in line:
                continue
            text, triplets_str = line.strip().split('####')
            try:
                triplets = ast.literal_eval(triplets_str)
                
                # Handle cases where the text file has an empty list []
                if not triplets:
                    parsed_data.append({
                        'text': text,
                        'aspect': '',
                        'category': '',
                        'sentiment': 'neutral'
                    })
                    continue
                    
                for triplet in triplets:
                    aspect_term = triplet[0]
                    aspect_category = triplet[1]
                    polarity = triplet[2]
                    
                    if polarity in ['positive', 'negative', 'neutral']:
                        parsed_data.append({
                            'text': text,
                            'aspect': aspect_term,
                            'category': aspect_category,
                            'sentiment': polarity
                        })
            except Exception:
                continue
    return pd.DataFrame(parsed_data)

def combine_all_english_domains(base_dir):
    """Crawls the data directory to safely find and merge only training datasets."""
    all_dfs = []
    repo_path = os.path.join(base_dir, 'M-ABSA/data')
    
    if not os.path.exists(repo_path):
        print(f"❌ Critical Error: The folder '{repo_path}' does not exist.")
        return pd.DataFrame()

    print("🔍 Searching for designated English training files...")
    
    # Target whitelist for training data files only
    allowed_training_files = ['train.txt', 'absa_balanced_dataset_10k.txt', 'absa_combined_output.txt']
    
    for root, dirs, files in os.walk(repo_path):
        for file in files:
            # FIXED: Only process if the file is explicitly in our training whitelist
            if file in allowed_training_files and '/en' in root.replace('\\', '/'):
                full_path = os.path.join(root, file)
                path_parts = full_path.replace('\\', '/').split('/')
                
                try:
                    en_index = path_parts.index('en')
                    # If it's one of your new custom files, label by filename base
                    if file in ['single_column_output.txt', 'absa_combined_output.txt']:
                        domain_name = f"synthetic_{file.split('_')[0]}" 
                    elif en_index == len(path_parts) - 2:
                        domain_name = path_parts[en_index - 1]
                    else:
                        domain_name = path_parts[en_index + 1]
                except ValueError:
                    domain_name = "unknown"

                print(f"Found dataset: Domain -> {domain_name} | File -> {file}")
                
                domain_df = load_mabsa_data(full_path)
                if not domain_df.empty:
                    domain_df['domain'] = domain_name
                    all_dfs.append(domain_df)
                
    if not all_dfs:
        print("❌ No valid training text files were found inside the data/ folder.")
        return pd.DataFrame()
        
    combined_df = pd.concat(all_dfs, ignore_index=True)
    return combined_df

if __name__ == "__main__":
    current_directory = os.getcwd() 
    combined_data = combine_all_english_domains(current_directory)
    
    if not combined_data.empty:
        print(f"\n✅ Aggregation Complete!")
        print(f"Total rows extracted: {len(combined_data)}")
        print("\nDistribution across domains:")
        print(combined_data['domain'].value_counts())
        
        os.makedirs('data', exist_ok=True)
        output_file = 'data/master_mabsa_english_train.csv'
        combined_data.to_csv(output_file, index=False)
        print(f"\n✅ Master dataset successfully saved to '{output_file}'")