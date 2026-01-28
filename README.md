# Transformer Encoder - Autoencoding (Masked Language Model)

This repository contains a PyTorch implementation of a **Transformer Encoder** designed for **Masked Language Modeling (MLM)**. It demonstrates the core mechanisms of self-attention and positional encoding to reconstruct masked tokens in a sentence.

## Project Title
**Transformer Encoder – Autoencoding**

## Overview
The goal is to understand how BERT-like models utilize bidirectional context to predict missing information.
This implementation builds the Transformer from scratch, including:
- Multi-Head Self Attention
- Positional Encoding
- Feed-Forward Networks
- Residual Connections & Layer Normalization

## Architecture
```
      +-----------------------+
      |  MLM Projection Head  |  -> Softmax -> Probabilities
      +-----------------------+
                ^
                |
      +-----------------------+  <-- Stack of N Encoder Layers
      |    Add & Norm         |
      |   Feed Forward        |
      |    Add & Norm         |
      |  Multi-Head Attn      |
      +-----------------------+
                ^
                |
      +-----------------------+
      | Positional Encoding   |
      +-----------------------+
                ^
                |
      +-----------------------+
      |   Input Embeddings    |
      +-----------------------+
```

## Dataset
We use a purpose-built dataset of sentences with masked keywords:
- Input: `Transformers use [MASK] attention`
- Target: `self`

## How to Run

1. **Install Dependencies**
   ```bash
   pip install torch matplotlib seaborn
   ```

2. **Train and Visualize**
   ```bash
   python train_mlm.py
   ```
   This script will:
   - Train the encoder on the small dataset.
   - Print the predicted missing words.
   - Save attention heatmaps to the `results/` folder.

## Results
### Sample Predictions
After training (~200 epochs):
- `Transformers use [MASK] attention` -> **self**
- `Mars is called the [MASK] planet` -> **red**

### Visualization
The attention map below shows how words attend to each other.
*(Note: Generated after running the script)*
![Attention Map](results/results/attention_map.png)

## Theoretical Concepts
- **Masked Language Modeling (MLM)**: Randomly masking part of the input and training the model to predict the original token based on context.
- **Self-Attention**: Allows the model to weigh the importance of different words in the sentence relative to the current word being processed.
