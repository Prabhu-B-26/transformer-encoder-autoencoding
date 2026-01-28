import torch
import torch.nn as nn
from attention import MultiHeadAttention

class FeedForward(nn.Module):
    def __init__(self, d_model, d_ff, dropout=0.1):
        super(FeedForward, self).__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.relu = nn.ReLU()

    def forward(self, x):
        return self.linear2(self.dropout(self.relu(self.linear1(x))))

class EncoderLayer(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        super(EncoderLayer, self).__init__()
        self.self_attn = MultiHeadAttention(d_model, num_heads)
        self.ffn = FeedForward(d_model, d_ff, dropout)
        
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        # 1. Self Attention with Residual connection and LayerNorm
        attn_output, attn_weights = self.self_attn(x, mask)
        x = self.norm1(x + self.dropout1(attn_output))
        
        # 2. Feed Forward with Residual connection and LayerNorm
        ffn_output = self.ffn(x)
        x = self.norm2(x + self.dropout2(ffn_output))
        
        return x, attn_weights

class TransformerEncoder(nn.Module):
    def __init__(self, vocab_size, d_model, num_heads, num_layers, d_ff, max_len=500, dropout=0.1):
        super(TransformerEncoder, self).__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pos_encoding = None # To be injected or instantiated if passed
        self.layers = nn.ModuleList([
            EncoderLayer(d_model, num_heads, d_ff, dropout) for _ in range(num_layers)
        ])
        self.dropout = nn.Dropout(dropout)

    def set_positional_encoding(self, pos_encoding_module):
        self.pos_encoding = pos_encoding_module

    def forward(self, x, mask=None):
        # x: (batch_size, seq_len) (indices)
        
        # Embedding
        x = self.embedding(x) # (batch_size, seq_len, d_model)
        
        # Positional Encoding
        if self.pos_encoding:
            x = self.pos_encoding(x)
            
        x = self.dropout(x)
        
        all_attn_weights = []
        
        for layer in self.layers:
            x, weights = layer(x, mask)
            all_attn_weights.append(weights)
            
        return x, all_attn_weights
