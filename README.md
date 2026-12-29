# ChatModel

An end-to-end project for building and training a small **GPT-style decoder-only Transformer** language model from scratch on exported **WhatsApp chat data**. It walks through the full pipeline: cleaning raw chat exports, training a custom Byte Pair Encoding (BPE) tokenizer, implementing a Transformer in PyTorch, and pre-training the model locally.

> **Privacy note:** Personal chat exports, cleaned corpora, trained tokenizer binaries, and model checkpoints are excluded via `.gitignore`. Only the code, notebooks, template documentation, and folder layout are tracked in this repository.

## Project Structure

```text
ChatModel/
├── data/
│   ├── WhatsAppTemplate.md          # Expected WhatsApp export format
│   └── private/                     # Place raw exported .txt chat files here (gitignored)
├── minbpe/                          # Byte Pair Encoding (BPE) tokenizer implementation
│   ├── __init__.py
│   ├── base.py                      # Base tokenizer class, save/load utilities
│   ├── basic.py                     # BasicTokenizer used in the pipeline
│   ├── regex.py                     # Regex-based BPE tokenizer
│   └── gpt4.py                      # GPT-4 style regex tokenizer
├── transformer/
│   └── model.py                     # PyTorch GPTLanguageModel (Head, MHA, Block, generate)
├── notebooks/
│   ├── 1_DataCleaning.ipynb         # Parse & clean raw WhatsApp exports into a text corpus
│   ├── 2_Byte_pair_encoding.ipynb   # Train BPE tokenizer & register special tokens
│   ├── 3_TransformerModel.ipynb     # Build and test Transformer components step by step
│   └── 4_1_ModelTrainingAllBatches.ipynb  # Train GPTLanguageModel & plot train/val loss
└── output/                          # Generated artifacts (gitignored; layout preserved)
    ├── tokenizer/                   # Saved tokenizer (.model / .vocab)
    └── pre_training/                # Saved training checkpoints (.pth)
```

## Pipeline Overview

1. **Data Cleaning (`notebooks/1_DataCleaning.ipynb`)**
   - Reads exported WhatsApp `.txt` files placed in `data/private/`.
   - Parses messages into a structured table (`timestamp`, `sender`, `message`) following [data/WhatsAppTemplate.md](data/WhatsAppTemplate.md).
   - Cleans and merges conversations into a single text sequence saved to `output/combined_text.txt`.

2. **Tokenizer Training (`notebooks/2_Byte_pair_encoding.ipynb`)**
   - Uses `minbpe.BasicTokenizer` to learn a custom BPE vocabulary from `output/combined_text.txt`.
   - Inspects vocabulary tokens, verifies encode/decode round-trips, and adds special tokens for downstream fine-tuning.
   - Saves the trained tokenizer to `output/tokenizer/my_tokenizer.model` (and `.vocab`).

3. **Transformer Model (`transformer/model.py` & `notebooks/3_TransformerModel.ipynb`)**
   - Implements a decoder-only GPT architecture from scratch in PyTorch:
     - `Head` — causal masked self-attention head
     - `MultiHeadAttention` — parallel attention heads with output projection
     - `FeedForward` — two-layer MLP with ReLU and dropout
     - `Block` — pre-LayerNorm Transformer block with residual connections
     - `GPTLanguageModel` — token + positional embeddings, stacked blocks, language modeling head, `generate()`, and `advanced_generation()` (temperature, top-k, top-p)

4. **Pre-Training (`notebooks/4_1_ModelTrainingAllBatches.ipynb`)**
   - Loads the trained tokenizer and encodes `output/combined_text.txt`.
   - Splits tokens into 90% train / 10% validation and builds sliding-window PyTorch `Dataset`/`DataLoader` batches.
   - Default configuration in the notebook:
     - `block_size = 128`, `batch_size = 8`
     - `n_embd = 256`, `n_head = 4`, `n_layer = 2`, `dropout = 0.1`
     - Optimizer: `AdamW` (`lr = 3e-4`)
   - Auto-selects device (`cuda`, Apple Silicon `mps`, or `cpu`).
   - Evaluates train/validation loss periodically, saves checkpoints to `output/pre_training/`, plots loss curves, and runs a sample text generation.

## Getting Started

### 1. Prerequisites
- Python 3.10+ (tested on macOS Apple Silicon with Python 3.13 & PyTorch)
- Packages: `torch`, `matplotlib`, `jupyter` (plus `pandas` if used in data cleaning)

### 2. Add Your Data
Export one or more WhatsApp chats as text (matching the format in [data/WhatsAppTemplate.md](data/WhatsAppTemplate.md)) and place them in:

```text
data/private/
```

### 3. Run the Notebooks in Order
Start Jupyter from the repository root and run:

1. `notebooks/1_DataCleaning.ipynb`
2. `notebooks/2_Byte_pair_encoding.ipynb`
3. `notebooks/3_TransformerModel.ipynb` *(optional walkthrough & sanity checks)*
4. `notebooks/4_1_ModelTrainingAllBatches.ipynb`

### Notes
- **macOS / Apple Silicon:** `torch.compile()` is intentionally omitted in `4_1_ModelTrainingAllBatches.ipynb` because Inductor compilation can hang or crash the kernel on CPU/MPS under memory-constrained environments. Eager mode on `mps` runs smoothly.
- **Overfitting on small datasets:** With small chat corpora and a stride-1 sliding window, validation loss can rise after a few hundred steps while training loss drops quickly. Increasing `dropout`, adding `weight_decay` in `AdamW`, reducing model size, or saving only the best validation checkpoint helps curb overfitting.
- **Keeping private data out of Git:** Always keep raw chats under `data/private/` and generated artifacts under `output/`, and consider clearing notebook outputs before committing (`jupyter nbconvert --clear-output --inplace notebooks/*.ipynb`).
