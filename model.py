import torch
import torch.nn as nn
import torch.nn.functional as F

class AspectAttention(nn.Module):
    def __init__(self, hidden_dim, embed_dim):
        super(AspectAttention, self).__init__()
        # A linear layer to project the aspect and sentence into the same attention space
        self.attention_weights = nn.Linear((hidden_dim * 2) + embed_dim, hidden_dim * 2)
        self.context_vector = nn.Linear(hidden_dim * 2, 1, bias=False)

    def forward(self, lstm_outputs, aspect_repr):
        batch_size, seq_len, _ = lstm_outputs.size()
        
        # Duplicate the aspect representation for every word in the sentence
        aspect_expanded = aspect_repr.unsqueeze(1).expand(-1, seq_len, -1)
        
        # Concatenate the LSTM hidden states with the Aspect representation
        combined = torch.cat((lstm_outputs, aspect_expanded), dim=-1)
        
        # Calculate alignment scores
        energy = torch.tanh(self.attention_weights(combined))
        attention_scores = self.context_vector(energy).squeeze(2)
        
        # Convert scores to probabilities (weights sum to 1)
        alpha = F.softmax(attention_scores, dim=1)
        
        # Multiply the original LSTM outputs by the attention weights
        context = torch.bmm(alpha.unsqueeze(1), lstm_outputs).squeeze(1)
        
        return context, alpha

class ABSAClassifier(nn.Module):
    # UPGRADED: hidden_dim is now 256, num_classes is 3
    def __init__(self, embedding_matrix, hidden_dim=256, dropout_rate=0.5, num_classes=3):
        super(ABSAClassifier, self).__init__()
        
        vocab_size, embed_dim = embedding_matrix.shape
        
        # 1. The Embedding Layer
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.embedding.weight = nn.Parameter(embedding_matrix)
        self.embedding.weight.requires_grad = True 
        
        # 2. The Upgraded BiLSTM Layer
        # num_layers=2 for deeper feature extraction, dropout added between layers
        self.lstm = nn.LSTM(embed_dim, hidden_dim, 
                            num_layers=2, 
                            batch_first=True, 
                            bidirectional=True,
                            dropout=0.3)
        
        # 3. The Custom Attention Mechanism
        self.attention = AspectAttention(hidden_dim, embed_dim)
        
        # 4. Aggressive Regularization
        self.dropout = nn.Dropout(dropout_rate)
        
        # 5. Final Classification Head (Outputting 3 classes)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 2, 64),
            nn.ReLU(),
            self.dropout,
            nn.Linear(64, num_classes) # Changed from 2 to num_classes
        )

    def forward(self, text_seq, aspect_seq):
        text_emb = self.embedding(text_seq)
        aspect_emb = self.embedding(aspect_seq)
        
        text_emb = self.dropout(text_emb)
        aspect_emb = self.dropout(aspect_emb)
        
        lstm_out, (hidden, cell) = self.lstm(text_emb)
        
        aspect_repr = torch.mean(aspect_emb, dim=1)
        
        context_vector, attention_weights = self.attention(lstm_out, aspect_repr)
        
        logits = self.classifier(context_vector)
        
        return logits