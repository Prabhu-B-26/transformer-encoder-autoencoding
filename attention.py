import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads):
        super(MultiHeadAttention, self).__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        
        # Linear layers for Query, Key, Value
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        
        # Output linear layer
        self.W_o = nn.Linear(d_model, d_model)
        
    def scaled_dot_product_attention(self, Q, K, V, mask=None):
        """
        Q, K, V shape: (batch_size, num_heads, seq_len, d_k)
        mask: (batch_size, 1, 1, seq_len) or similar
        """
        # 1. Dot product Q and K^T
        # K transpose: (batch_size, num_heads, d_k, seq_len)
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)
        
        # 2. Apply mask (if provided)
        if mask is not None:
             # Mask entries where mask == 0 (or False) by setting them to -infinity
            scores = scores.masked_fill(mask == 0, -1e9)
        
        # 3. Softmax
        attn_weights = F.softmax(scores, dim=-1)
        
        # 4. Multiply by V
        output = torch.matmul(attn_weights, V)
        
        return output, attn_weights

    def forward(self, x, mask=None):
        """
        x: (batch_size, seq_len, d_model)
        mask: optional mask
        """
        batch_size = x.size(0)
        
        # 1. Linear projections for Q, K, V
        # Reshape to (batch_size, seq_len, num_heads, d_k) then transpose to (batch_size, num_heads, seq_len, d_k)
        Q = self.W_q(x).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        K = self.W_k(x).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        V = self.W_v(x).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        
        # 2. Attention mechanism
        attn_output, attn_weights = self.scaled_dot_product_attention(Q, K, V, mask)
        
        # 3. Concatenate heads
        # Output is (batch_size, num_heads, seq_len, d_k) -> transpose -> (batch_size, seq_len, num_heads, d_k)
        # Then flatten the last two dimensions -> (batch_size, seq_len, d_model)
        attn_output = attn_output.transpose(1, 2).contiguous().view(batch_size, -1, self.d_model)
        
        # 4. Final linear layer
        output = self.W_o(attn_output)
        
        return output, attn_weights
