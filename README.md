# HindiLLM: A Transformer Language Model Built from Scratch

HindiLLM is an end-to-end autoregressive language-modeling project for Hindi. It implements a Byte Pair Encoding (BPE) tokenizer, a decoder-only Transformer, and the complete training and evaluation pipeline using PyTorch.

The project was developed as part of IIT Delhi's COL772 coursework and focuses on implementing the core components of a language model directly rather than relying on a pretrained model or a high-level Transformer library.

## Highlights

- Implemented a deterministic BPE tokenizer from scratch, including vocabulary construction, merge learning, serialization, unknown-token handling, and exact text reconstruction.
- Built a decoder-only Transformer with causal multi-head self-attention, sinusoidal positional encodings, pre-layer normalization, residual connections, and GELU feed-forward blocks.
- Added support for standard scaled dot-product attention and tanh-clipped attention.
- Developed a next-token training pipeline with dynamic padding, attention masks, mixed-precision training, gradient accumulation, gradient clipping, cosine learning-rate decay, checkpointing, and early stopping.
- Used tied input and output embeddings to reduce the parameter count and improve parameter efficiency.
- Produced a portable model checkpoint and tokenizer that pass the repository's end-to-end compatibility checker.

## Model and Tokenizer

| Component | Configuration |
| --- | --- |
| Architecture | Decoder-only Transformer |
| Parameters | 11.5 million |
| Transformer layers | 6 |
| Hidden dimension | 256 |
| Attention heads | 8 |
| Head dimension | 32 |
| Tokenizer | Custom BPE |
| Vocabulary size | 26,305 tokens |
| Context behavior | Causal next-token prediction |

Tokenizer evaluation on the 5,000-sentence validation corpus:

| Metric | Result |
| --- | ---: |
| Exact encode/decode consistency | 100% |
| Out-of-vocabulary rate | 0.00% |
| Compression ratio | 0.2198 tokens per character |

The included final checkpoint was trained on the complete available corpus. The reported tokenizer metrics are descriptive measurements of the included artifact; they are not intended as comparisons with external models.

## Architecture

```text
Hindi text
    |
    v
Custom BPE tokenizer
    |
    v
Token embeddings + sinusoidal positional encodings
    |
    v
6 x [pre-norm causal self-attention + feed-forward network]
    |
    v
Final layer normalization
    |
    v
Tied vocabulary projection
    |
    v
Next-token logits
```

Padding and future tokens are excluded through a combined padding and causal attention mask. During training, each token sequence is shifted by one position to construct next-token inputs and labels.

## Repository Structure

```text
.
├── data/                       # Tokenizer, training, and validation corpora
├── parta/
│   ├── model.py                # Transformer and batching implementation
│   └── check.py                # Model correctness runner
├── partb/
│   ├── bpe_tokenizer.py        # BPE tokenizer implementation
│   ├── train_tokenizer.py      # Tokenizer training entry point
│   ├── evaluate_tokenizer.py   # Tokenizer evaluation utilities
│   └── final_tokenizer/        # Serialized tokenizer artifact
├── partc/
│   ├── train_model.py          # Language-model training pipeline
│   ├── utils.py                # Dataset and checkpoint utilities
│   └── final_model/            # Trained model checkpoint
├── model_format_checker.py     # End-to-end compatibility check
└── run_part*.sh                # Assignment entry-point scripts
```

## Getting Started

### Requirements

- Python 3.10 or newer
- PyTorch
- NumPy
- tqdm

Install the Python dependencies in an isolated environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install torch numpy tqdm
```

### Train the tokenizer

```bash
python3 -m partb.train_tokenizer \
  --input_corpus_path ./data/tokenizer_corpus.txt \
  --train_path ./data/train.txt \
  --output_tokenizer_path ./partb/final_tokenizer/
```

The default requested vocabulary size is 28,000. Training can stop earlier when no sufficiently frequent merge candidates remain.

### Evaluate the tokenizer

```bash
python3 -m partb.evaluate_tokenizer \
  --input_corpus_path ./data/valid.txt \
  --tokenizer_path ./partb/final_tokenizer/ \
  --num_processes 4
```

### Train the language model

```bash
python3 -m partc.train_model \
  --train_path ./data/train.txt \
  --valid_path ./data/valid.txt \
  --tokenizer_path ./partb/final_tokenizer/ \
  --output_model_path ./partc/final_model/
```

Architecture and optimization settings can be changed through command-line arguments. Run the following command for the complete list:

```bash
python3 -m partc.train_model --help
```

### Verify the saved artifacts

```bash
python3 model_format_checker.py \
  --model_path ./partc/final_model/ \
  --tokenizer_path ./partb/final_tokenizer/
```

This check loads both artifacts, tokenizes a batch of Hindi sentences, applies dynamic padding, runs inference, and verifies the output dimensions.

## Training Features

- Reproducible random seeding
- AdamW optimization
- Warm-up followed by cosine learning-rate decay
- Gradient accumulation and norm clipping
- CUDA automatic mixed precision when available
- Validation loss, perplexity, and bits-per-character tracking
- Early stopping based on validation bits per character
- Best-checkpoint selection and CPU-portable serialization
- Optional full-corpus final training mode

## Technical Scope

This repository is an educational implementation intended to demonstrate the mechanics of tokenization and autoregressive Transformer training. Its scale and dataset are considerably smaller than production large language models, and it should not be interpreted as a general-purpose conversational Hindi model.
