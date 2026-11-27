# HindiLLM: A Hindi Language Model Built from Scratch

HindiLLM is an end-to-end autoregressive language model for Hindi, written in PyTorch. Every core component is implemented directly: a Byte Pair Encoding (BPE) tokenizer, a decoder-only Transformer, and the full training and evaluation pipeline. No pretrained model or high-level Transformer library is used.

## Highlights

- **Tokenizer from scratch:** a deterministic BPE tokenizer covering vocabulary construction, merge learning, serialization, unknown-token handling and exact text reconstruction.
- **Decoder-only Transformer:** causal multi-head self-attention, sinusoidal positional encodings, pre-layer normalization, residual connections and GELU feed-forward blocks.
- **Two attention variants:** standard scaled dot-product attention and tanh-clipped attention.
- **Complete training pipeline:** next-token prediction with dynamic padding, attention masks, mixed-precision training, gradient accumulation, gradient clipping, cosine learning-rate decay, checkpointing and early stopping.
- **Parameter-efficient design:** tied input and output embeddings reduce the parameter count.
- **Portable artifacts:** the saved model checkpoint and tokenizer pass an end-to-end compatibility check.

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

Tokenizer results on a 5,000-sentence validation corpus:

| Metric | Result |
| --- | ---: |
| Exact encode/decode consistency | 100% |
| Out-of-vocabulary rate | 0.00% |
| Compression ratio | 0.2198 tokens per character |

The final checkpoint was trained on the full available corpus. The tokenizer metrics describe the included artifact and are not meant as comparisons with external models.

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

A combined padding and causal attention mask keeps the model from attending to padding or future tokens. During training, each token sequence is shifted by one position to create next-token inputs and labels.

## Repository Structure

```text
.
├── data/                       # Tokenizer, training and validation corpora
├── parta/
│   ├── model.py                # Transformer and batching implementation
│   └── check.py                # Model correctness checks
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
└── run_part*.sh                # Shell entry points for each component
```

## Getting Started

### Requirements

- Python 3.10 or newer
- PyTorch
- NumPy
- tqdm

Install the dependencies in an isolated environment:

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

The default target vocabulary size is 28,000. Training stops early if no sufficiently frequent merge candidates remain.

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

Architecture and optimization settings are configurable through command-line arguments. To see the full list:

```bash
python3 -m partc.train_model --help
```

### Verify the saved artifacts

```bash
python3 model_format_checker.py \
  --model_path ./partc/final_model/ \
  --tokenizer_path ./partb/final_tokenizer/
```

This loads both artifacts, tokenizes a batch of Hindi sentences, applies dynamic padding, runs inference and checks the output dimensions.

## Training Features

- Reproducible random seeding
- AdamW optimization
- Warm-up followed by cosine learning-rate decay
- Gradient accumulation and norm clipping
- CUDA automatic mixed precision when available
- Validation loss, perplexity and bits-per-character tracking
- Early stopping based on validation bits per character
- Best-checkpoint selection and CPU-portable serialization
- Optional full-corpus final training mode

## Scope

HindiLLM is a learning-focused implementation that shows how tokenization and autoregressive Transformer training work end to end. Its model size and dataset are far smaller than those of production large language models, and it is not a general-purpose conversational Hindi model.
