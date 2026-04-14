#  "Attention Is All You Need" - PyTorch Implementation

<!-- ![PyTorch](https://img.shields.io/badge/PyTorch-%23EE4C2C.svg?style=for-the-badge&logo=PyTorch&logoColor=white)
![Python](https://img.shields.io/badge/python-3670A0?style=for-the-badge&logo=python&logoColor=ffdd54) -->

A from-scratch, mathematically PyTorch implementation of the original Transformer architecture proposed in the  paper [Attention Is All You Need](https://arxiv.org/abs/1706.03762).

The goal of this project was to bypass high-level abstractions (like `nn.Transformer`) to build and understand the core tensor operations, dimensional transformations, and attention mechanisms that power modern Large Language Models.

## Core Paper Implementations

This repository manually implements the following concepts from the paper:
* **Scaled Dot-Product Attention:** Matrix multiplications with $\sqrt{d_k}$ scaling to prevent vanishing gradients.
* **Multi-Head Attention:** Custom linear projections to split $Q, K, V$ into multiple sub-spaces, allowing the model to jointly attend to information from different representation subspaces.
* **Positional Encoding:** Fixed trigonometric (Sine and Cosine) functions to inject sequence order without recurrence.
* **Masking:** Both padding masks (to ignore `<PAD>` tokens) and causal masks (to prevent leftward information flow in the decoder).
* **Autoregressive Decoding:** Greedy and Beam Search decoding strategies for text generation.

## Repository Structure

* `model.py`: The core architecture (Encoder, Decoder, Attention Blocks, Feed Forward).
* `dataset.py`: Dynamic padding, tokenization, and causal mask generation.
* `train.py`: The custom training loop with cross-entropy loss and label smoothing.
* `translate.py`: The inference script for sequence-to-sequence translation.
* `Beam_Search.ipynb`: An algorithmic expansion replacing greedy decoding with beam search.
* `attention_visual.ipynb`: Extracts internal cross-attention matrices to visually prove linguistic alignment.

<!-- ## 🚀 Running the Code

**1. Install Dependencies:**
```bash
pip install torch datasets tokenizers torchmetrics altair pandas -->