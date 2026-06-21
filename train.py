import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import os
import pickle

# Import the upgraded architecture
from model import ABSAClassifier

class ABSADataset(Dataset):
    """PyTorch Dataset wrapper for our processed sequences."""
    def __init__(self, dataframe):
        self.texts = torch.tensor(dataframe['text_seq'].tolist(), dtype=torch.long)
        self.aspects = torch.tensor(dataframe['aspect_seq'].tolist(), dtype=torch.long)
        self.labels = torch.tensor(dataframe['label'].tolist(), dtype=torch.long)

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        return self.texts[idx], self.aspects[idx], self.labels[idx]

def train_model():
    # 1. Hardware Optimization
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"🚀 Initializing training on: {device}")

    # 2. Load Artifacts
    if not os.path.exists('artifacts/processed_data.pkl'):
        print("❌ Error: Processed data not found. Run preprocess.py first.")
        return

    df = pd.read_pickle('artifacts/processed_data.pkl')
    embedding_matrix = torch.load('artifacts/embedding_matrix.pt')
    
    # 3. Train/Validation Split (80% training, 20% validation)
    train_df, val_df = train_test_split(df, test_size=0.2, random_state=42)
    
    train_dataset = ABSADataset(train_df)
    val_dataset = ABSADataset(val_df)
    
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False)
    
    print(f"📦 Training samples: {len(train_dataset)} | Validation samples: {len(val_dataset)}")

    # 4. Initialize the Upgraded Model (256 hidden dims, 3 classes)
    model = ABSAClassifier(embedding_matrix, hidden_dim=256, dropout_rate=0.5, num_classes=3).to(device)
    
    # 5. Define Loss and Optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    epochs = 10
    best_val_acc = 0.0
    
    print("\n🔥 Starting Training Loop...")
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        
        # --- Training Phase ---
        for texts, aspects, labels in train_loader:
            texts, aspects, labels = texts.to(device), aspects.to(device), labels.to(device)
            
            optimizer.zero_grad()
            
            predictions = model(texts, aspects)
            loss = criterion(predictions, labels)
            loss.backward()
            
            # --- GRADIENT CLIPPING ---
            # This protects the multi-layer LSTM from mathematical explosion
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            optimizer.step()
            total_loss += loss.item()
            
        avg_train_loss = total_loss / len(train_loader)
        
        # --- Validation Phase ---
        model.eval() 
        all_preds = []
        all_labels = []
        
        with torch.no_grad():
            for texts, aspects, labels in val_loader:
                texts, aspects, labels = texts.to(device), aspects.to(device), labels.to(device)
                predictions = model(texts, aspects)
                
                _, predicted_classes = torch.max(predictions, 1)
                
                all_preds.extend(predicted_classes.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                
        val_acc = accuracy_score(all_labels, all_preds)
        
        print(f"Epoch [{epoch+1}/{epochs}] | Train Loss: {avg_train_loss:.4f} | Val Accuracy: {val_acc:.4f}")
        
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), 'artifacts/absa_model.pth')
            print(f"   🌟 New best model saved! (Accuracy: {val_acc:.4f})")

    print("\n✅ Training Complete!")
    print(f"Highest Validation Accuracy: {best_val_acc:.4f}")
    
    # UPGRADED: Added the Neutral class to the evaluation report
    print("\nFinal Classification Report:")
    
    # Define the master list of names mapping to 0, 1, and 2
    master_names = ["Negative", "Positive", "Neutral"]
    
    # Figure out exactly which labels actually exist in this specific validation run
    present_labels = sorted(list(set(all_labels) | set(all_preds)))
    present_names = [master_names[i] for i in present_labels]
    
    # Print the report dynamically, safely ignoring any classes with 0 samples
    print(classification_report(all_labels, all_preds, labels=present_labels, target_names=present_names, zero_division=0))

if __name__ == "__main__":
    train_model()