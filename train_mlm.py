import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import os
from encoder import TransformerEncoder
from positional_encoding import PositionalEncoding

# ==========================================
# 1. Dataset Configuration
# ==========================================
sentences = [
    "Transformers use [MASK] attention",          # Expected: self
    "Mars is called the [MASK] planet",           # Expected: red
    "Online learning improves [MASK] access",     # Expected: educational
    "Exercise improves [MASK] health",            # Expected: mental
    "Cricket is a [MASK] sport",                  # Expected: popular
    "Python is a [MASK] language",                # Expected: programming
    "Neural networks have [MASK] layers",         # Expected: hidden
    "Trees reduce [MASK] pollution",              # Expected: air
    "Robots perform [MASK] tasks",                # Expected: repetitive
    "Solar power is a [MASK] source"              # Expected: renewable
]

targets = [
    "self", "red", "educational", "mental", "popular", 
    "programming", "hidden", "air", "repetitive", "renewable"
]

# Simple Tokenizer (Word-level)
special_tokens = {"[PAD]": 0, "[MASK]": 1, "[CLS]": 2}
word_to_idx = special_tokens.copy()
idx_to_word = {v: k for k, v in word_to_idx.items()}

# Build Vocabulary
for s in sentences:
    for w in s.split():
        if w not in word_to_idx:
            idx_to_word[len(word_to_idx)] = w
            word_to_idx[w] = len(word_to_idx)
            
for t in targets:
    if t not in word_to_idx:
        idx_to_word[len(word_to_idx)] = t
        word_to_idx[t] = len(word_to_idx)

vocab_size = len(word_to_idx)
print(f"Vocabulary Size: {vocab_size}")

# Encode Data
def encode_sentence(sent):
    return [word_to_idx.get(w, word_to_idx["[PAD]"]) for w in sent.split()]

X_train_data = [encode_sentence(s) for s in sentences]

# Pad to max length
max_seq_len = max(len(x) for x in X_train_data)
# Let's verify lengths and pad just in case, though they are short
X_train_padded = []
for x in X_train_data:
    pad_len = max_seq_len - len(x)
    X_train_padded.append(x + [word_to_idx["[PAD]"]] * pad_len)

X_train_tensor = torch.tensor(X_train_padded)

# Prepare Labels: We only care about the [MASK] positions
y_train_tensor = torch.zeros_like(X_train_tensor)
mask_positions = []

target_indices = [word_to_idx[t] for t in targets]

for i, x in enumerate(X_train_padded):
    try:
        mask_idx = x.index(word_to_idx["[MASK]"])
        y_train_tensor[i, mask_idx] = target_indices[i]
        mask_positions.append(mask_idx)
    except ValueError:
        pass # Should not happen with this dataset

# ==========================================
# 2. Model Definition
# ==========================================
class MLMModel(nn.Module):
    def __init__(self, vocab_size, d_model=64, num_heads=4, num_layers=2, d_ff=256):
        super(MLMModel, self).__init__()
        self.encoder = TransformerEncoder(vocab_size, d_model, num_heads, num_layers, d_ff)
        self.pos_encoder = PositionalEncoding(d_model)
        self.encoder.set_positional_encoding(self.pos_encoder)
        
        # Classification head for MLM (predict word at mask)
        self.mlm_head = nn.Linear(d_model, vocab_size)
    
    def forward(self, x, mask=None):
        encoded, attn_weights = self.encoder(x, mask)
        logits = self.mlm_head(encoded) # (batch, seq_len, vocab_size)
        return logits, attn_weights

model = MLMModel(vocab_size)
criterion = nn.CrossEntropyLoss(ignore_index=0) # Ignore PAD index 0 in loss if it was there (masked labels are 0 except at target)
# Actually for y_train_tensor, we initialized with 0. 
# But [PAD] is 0. We want to predict the target word.
# Correct approach for loss: Only calculate loss at [MASK] index.
# We will handle this in training loop or use ignore_index if non-masked are 0?
# Actually, the unmasked positions in y are 0. 'self' (target) definitely isn't 0.
# So ignore_index=0 works perfect as long as [PAD] is 0 and we want to ignore everything else we initialized to 0.

optimizer = optim.Adam(model.parameters(), lr=0.001)

# ==========================================
# 3. Training Loop
# ==========================================
epochs = 200 # Small dataset, needs overfitting
losses = []

print("Starting Training...")
model.train()
for epoch in range(epochs):
    optimizer.zero_grad()
    
    output, _ = model(X_train_tensor)
    
    # We rearrange output to (Batch * Seq, Vocab)
    # And target to (Batch * Seq)
    loss = criterion(output.view(-1, vocab_size), y_train_tensor.view(-1))
    
    loss.backward()
    optimizer.step()
    
    losses.append(loss.item())
    
    if (epoch+1) % 20 == 0:
        print(f"Epoch {epoch+1}/{epochs} | Loss: {loss.item():.4f}")

# ==========================================
# 4. Evaluation & Visualization
# ==========================================
print("\nEvaluation:")
model.eval()
if not os.path.exists("results"):
    os.makedirs("results")

with torch.no_grad():
    test_outputs, attn_weights = model(X_train_tensor)
    pred_indices = torch.argmax(test_outputs, dim=-1) # (Batch, Seq)

    # Check predictions
    for i in range(len(sentences)):
        mask_idx = mask_positions[i]
        predicted_idx = pred_indices[i][mask_idx].item()
        predicted_word = idx_to_word[predicted_idx]
        actual_word = targets[i]
        
        print(f"Input: {sentences[i]}")
        print(f"  Predicted: {predicted_word} | Actual: {actual_word} | {'✓' if predicted_word == actual_word else '✗'}")
    
    # Visualization of Attention (Last Layer)
    # Take the first sentence
    sent_idx = 0
    tokens = [idx_to_word[idx.item()] for idx in X_train_tensor[sent_idx] if idx.item() != 0] # Exclude pad for plot
    
    # attn_weights is list of (batch, num_heads, seq_len, seq_len)
    # Get last layer
    last_layer_attn = attn_weights[-1][sent_idx] # (num_heads, seq_len, seq_len)
    
    # Average across heads
    avg_attn = torch.mean(last_layer_attn, dim=0).cpu().numpy() # (seq_len, seq_len)
    
    # Crop to actual length
    valid_len = len(tokens)
    avg_attn = avg_attn[:valid_len, :valid_len]
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(avg_attn, xticklabels=tokens, yticklabels=tokens, cmap='viridis', annot=True)
    plt.title("Self-Attention Map (Avg across heads)")
    plt.xlabel("Key")
    plt.ylabel("Query")
    plt.savefig("results/attention_map.png")
    print("\nSaved attention visualization to results/attention_map.png")

# Also save loss plot
plt.figure()
plt.plot(losses)
plt.title("Training Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.savefig("results/loss_curve.png")
