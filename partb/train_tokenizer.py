import os
import time
from .bpe_tokenizer import BPETokenizer


def _read_lines(path):
    lines = []
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            lines.append(line.rstrip('\r\n'))
    return lines


def main(args):
    corpus = _read_lines(args.input_corpus_path)

    if args.train_path is not None:
        print(f"Loading training data from {args.train_path}...")
        corpus.extend(_read_lines(args.train_path))

        valid_path = os.path.join(os.path.dirname(args.train_path), "valid.txt")
        if args.include_valid_corpus and os.path.exists(valid_path):
            print(f"Loading validation data from {valid_path}...")
            corpus.extend(_read_lines(valid_path))

    print(f"Loaded {len(corpus)} sentences from the dataset.")
    tokenizer = BPETokenizer(args.vocab_size)
    st = time.time()
    tokenizer.train(corpus)
    en = time.time()

    print(f"Training completed in {en - st:.2f} seconds.")
    os.makedirs(args.output_tokenizer_path, exist_ok=True)
    tokenizer.save(args.output_tokenizer_path)
    print(f"Requested vocab size: {args.vocab_size}")
    print(f"Learned vocab size: {tokenizer.get_vocab_size()}")

    print(f"Sentence: {corpus[0]}")
    print(f"Tokens: {tokenizer.encode(corpus[0])}")
    print(f"Reconstructed: {tokenizer.decode(tokenizer.encode(corpus[0]))}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description='Train a BPE tokenizer on the provided dataset')
    parser.add_argument('--input_corpus_path', type=str, required=True, help='Path to the input corpus text file')
    parser.add_argument('--train_path', type=str, default=None, required=False, help='Path to the training data text file. Only used in Part C of the assignment.')
    parser.add_argument('--vocab_size', type=int, default=28000, help='Vocabulary size for the BPE tokenizer')
    parser.add_argument('--output_tokenizer_path', type=str, required=True, help='Path to save the trained tokenizer')
    parser.add_argument(
        '--include_valid_corpus',
        action=argparse.BooleanOptionalAction,
        default=False,
        help='When enabled, also include valid.txt from the same data directory during tokenizer training.',
    )
    args = parser.parse_args()

    main(args)
