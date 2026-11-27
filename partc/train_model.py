import argparse
import math
import os
import random
import time
from contextlib import nullcontext
from functools import partial
from typing import Dict

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader

from .utils import (
    NextTokenDataset,
    TrainableLanguageModel,
    clone_model_state_to_cpu,
    collate_language_modeling_batch,
    load_tokenizer,
    read_corpus_lines,
    resolve_output_checkpoint_path,
    tokenize_corpus,
)


def set_seeds_for_training(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def compute_loss_for_language_modeling(
    logits: torch.Tensor,
    labels: torch.Tensor,
    ignore_index: int,
    reduction: str = "mean",
    label_smoothing: float = 0.0,
) -> torch.Tensor:
    vocab_size = logits.size(-1)
    return F.cross_entropy(
        logits.reshape(-1, vocab_size),
        labels.reshape(-1),
        ignore_index=ignore_index,
        reduction=reduction,
        label_smoothing=label_smoothing,
    )


def compute_bits_per_character(total_loss_nats: float, total_characters: float) -> float:
    return total_loss_nats / max(1.0, total_characters) / math.log(2.0)


def build_language_model_config(args, vocab_size: int) -> Dict[str, int]:
    return {
        "vocab_size": vocab_size,
        "d_model": args.d_model,
        "n_heads": args.n_heads,
        "d_head": args.d_head,
        "n_layers": args.n_layers,
        "mode": args.mode,
        "tau": args.tau,
        "dropout": args.dropout,
    }


def create_data_loader(dataset, batch_size, shuffle, pad_token_id, seed, collate_fn):
    generator = torch.Generator()
    generator.manual_seed(seed)

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
        generator=generator,
        collate_fn=partial(collate_fn, pad_token_id=pad_token_id),
    )


def build_learning_rate_scheduler(
    optimizer, total_optimizer_steps, warmup_ratio, min_lr_ratio
):
    warmup_steps = max(1, int(total_optimizer_steps * warmup_ratio))

    def lr_lambda(current_step):
        if current_step < warmup_steps:
            return float(current_step + 1) / float(warmup_steps)

        progress = (current_step - warmup_steps) / max(
            1, total_optimizer_steps - warmup_steps
        )
        cosine_decay = 0.5 * (1.0 + math.cos(math.pi * progress))
        return max(min_lr_ratio, cosine_decay)

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def evaluate_language_model(model, data_loader, accelerator_device, pad_token_id):
    model.eval()
    total_loss = 0.0
    total_target_tokens = 0
    total_characters = 0.0

    with torch.inference_mode():
        for batch in data_loader:
            input_ids = batch["input_ids"].to(accelerator_device)
            attention_mask = batch["attention_mask"].to(accelerator_device)
            labels = batch["labels"].to(accelerator_device)
            char_counts = batch["char_counts"]

            logits = model(input_ids=input_ids, attention_mask=attention_mask)
            loss_sum = compute_loss_for_language_modeling(
                logits, labels, pad_token_id, reduction="sum"
            )
            target_tokens = int((labels != pad_token_id).sum().item())

            total_loss += float(loss_sum.item())
            total_target_tokens += target_tokens
            total_characters += float(char_counts.sum().item())

    average_loss = total_loss / max(1, total_target_tokens)
    perplexity = math.exp(min(average_loss, 20.0))
    bpc = compute_bits_per_character(total_loss, total_characters)
    return average_loss, perplexity, bpc


def main(args):
    set_seeds_for_training(args.seed)

    accelerator_device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    print(f"Using accelerator_device={accelerator_device}")

    tokenizer = load_tokenizer(args.tokenizer_path)
    vocab_size = tokenizer.get_vocab_size()
    pad_token_id = tokenizer.token_to_id.get(tokenizer.pad_token, 0)

    train_lines = read_corpus_lines(args.train_path, max_samples=args.max_train_samples)
    valid_lines = read_corpus_lines(args.valid_path, max_samples=args.max_valid_samples)
    tokenizer_corpus_path = os.path.join(
        os.path.dirname(os.path.abspath(args.train_path)), "tokenizer_corpus.txt"
    )
    tokenizer_corpus_lines = []
    if os.path.exists(tokenizer_corpus_path):
        tokenizer_corpus_lines = read_corpus_lines(tokenizer_corpus_path)

    if args.final_full_corpus_training:
        combined_train_lines = []
        combined_train_lines.extend(tokenizer_corpus_lines)
        combined_train_lines.extend(train_lines)
        combined_train_lines.extend(valid_lines)
        train_sequences, train_char_counts = tokenize_corpus(combined_train_lines, tokenizer)
        valid_sequences, valid_char_counts = [], []
        print(
            "Final full-corpus training mode: using tokenizer_corpus.txt + "
            "train.txt + valid.txt as the training corpus."
        )
    else:
        train_sequences, train_char_counts = tokenize_corpus(train_lines, tokenizer)
        valid_sequences, valid_char_counts = tokenize_corpus(valid_lines, tokenizer)

    if not train_sequences:
        raise ValueError("Training corpus produced no usable token sequences.")
    if not args.final_full_corpus_training and not valid_sequences:
        raise ValueError("Validation corpus produced no usable token sequences.")

    if args.final_full_corpus_training:
        print(f"Loaded {len(train_sequences)} training sequences.")
    else:
        print(
            f"Loaded {len(train_sequences)} training sequences and "
            f"{len(valid_sequences)} validation sequences."
        )
    print(
        f"Training with batch_size={args.batch_size}, "
        f"grad_accum_steps={args.grad_accum_steps}, "
        f"effective_batch_size={args.batch_size * args.grad_accum_steps}"
    )

    train_dataset = NextTokenDataset(train_sequences, train_char_counts)
    valid_dataset = (
        NextTokenDataset(valid_sequences, valid_char_counts)
        if not args.final_full_corpus_training
        else None
    )

    train_loader = create_data_loader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        pad_token_id=pad_token_id,
        seed=args.seed,
        collate_fn=collate_language_modeling_batch,
    )
    valid_loader = None
    if valid_dataset is not None:
        valid_loader = create_data_loader(
            valid_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            pad_token_id=pad_token_id,
            seed=args.seed,
            collate_fn=collate_language_modeling_batch,
        )

    model_config = build_language_model_config(args, vocab_size)
    model = TrainableLanguageModel(model_config).to(accelerator_device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
        betas=(0.9, 0.95),
    )
    total_optimizer_steps = max(
        1, math.ceil(len(train_loader) / args.grad_accum_steps) * args.epochs
    )
    scheduler = build_learning_rate_scheduler(
        optimizer,
        total_optimizer_steps=total_optimizer_steps,
        warmup_ratio=args.warmup_ratio,
        min_lr_ratio=args.min_lr_ratio,
    )
    use_cuda_mixed_precision = accelerator_device.type == "cuda"
    grad_scaler = torch.amp.GradScaler(
        "cuda", enabled=use_cuda_mixed_precision
    )

    best_validation_loss = float("inf")
    best_validation_perplexity = float("inf")
    best_validation_bpc = float("inf")
    best_epoch = 0
    best_model_state = None
    early_stopping_counter = 0

    training_start_time = time.time()

    for epoch_index in range(1, args.epochs + 1):
        model.train()
        epoch_loss_sum = 0.0
        epoch_target_tokens = 0
        epoch_characters = 0.0
        optimizer.zero_grad(set_to_none=True)

        for batch_index, batch in enumerate(train_loader, start=1):
            input_ids = batch["input_ids"].to(accelerator_device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(
                accelerator_device, non_blocking=True
            )
            labels = batch["labels"].to(accelerator_device, non_blocking=True)
            char_counts = batch["char_counts"]

            # Initiating forward pass for batch training.
            autocast_context = (
                torch.amp.autocast("cuda")
                if use_cuda_mixed_precision
                else nullcontext()
            )
            with autocast_context:
                logits = model(input_ids=input_ids, attention_mask=attention_mask)
                loss = compute_loss_for_language_modeling(
                    logits, labels, pad_token_id
                )

            loss_for_backward = loss / args.grad_accum_steps
            if use_cuda_mixed_precision:
                grad_scaler.scale(loss_for_backward).backward()
            else:
                loss_for_backward.backward()

            target_tokens = int((labels != pad_token_id).sum().item())
            epoch_loss_sum += float(loss.item()) * target_tokens
            epoch_target_tokens += target_tokens
            epoch_characters += float(char_counts.sum().item())
            should_step_optimizer = (
                batch_index % args.grad_accum_steps == 0
                or batch_index == len(train_loader)
            )
            if should_step_optimizer:
                if use_cuda_mixed_precision:
                    grad_scaler.unscale_(optimizer)
                clip_grad_norm_(model.parameters(), max_norm=args.grad_clip)
                if use_cuda_mixed_precision:
                    grad_scaler.step(optimizer)
                    grad_scaler.update()
                else:
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()

        train_loss = epoch_loss_sum / max(1, epoch_target_tokens)
        train_perplexity = math.exp(min(train_loss, 20.0))
        train_bpc = compute_bits_per_character(epoch_loss_sum, epoch_characters)
        if args.final_full_corpus_training:
            print(
                f"Epoch {epoch_index}/{args.epochs} | "
                f"train_loss={train_loss:.4f} | "
                f"train_ppl={train_perplexity:.2f} | "
                f"train_bpc={train_bpc:.4f}"
            )
        else:
            validation_loss, validation_perplexity, validation_bpc = evaluate_language_model(
                model,
                valid_loader,
                accelerator_device,
                pad_token_id,
            )

            print(
                f"Epoch {epoch_index}/{args.epochs} | "
                f"train_loss={train_loss:.4f} | "
                f"train_ppl={train_perplexity:.2f} | "
                f"train_bpc={train_bpc:.4f} | "
                f"valid_loss={validation_loss:.4f} | "
                f"valid_ppl={validation_perplexity:.2f} | "
                f"valid_bpc={validation_bpc:.4f}"
            )

            if (
                validation_bpc < best_validation_bpc
                or (
                    math.isclose(validation_bpc, best_validation_bpc, rel_tol=0.0, abs_tol=1e-12)
                    and validation_loss < best_validation_loss
                )
            ):
                best_validation_loss = validation_loss
                best_validation_perplexity = validation_perplexity
                best_validation_bpc = validation_bpc
                best_epoch = epoch_index
                best_model_state = clone_model_state_to_cpu(model)
                early_stopping_counter = 0
            else:
                early_stopping_counter += 1

            if early_stopping_counter >= args.early_stopping_patience:
                print(
                    "Early stopping triggered because validation BPC stopped improving."
                )
                break

    training_duration_seconds = time.time() - training_start_time
    save_path = resolve_output_checkpoint_path(args.output_model_path)

    if args.final_full_corpus_training:
        best_model_state = clone_model_state_to_cpu(model)
        best_epoch = args.epochs
        best_validation_loss = float("nan")
        best_validation_perplexity = float("nan")
        best_validation_bpc = float("nan")
    elif best_model_state is None:
        best_model_state = clone_model_state_to_cpu(model)

    checkpoint_payload = {
        "model_config": model_config,
        "model_state_dict": best_model_state,
        "tokenizer_path": os.path.abspath(args.tokenizer_path),
        "best_epoch": best_epoch,
        "best_validation_loss": best_validation_loss,
        "best_validation_perplexity": best_validation_perplexity,
        "best_validation_bpc": best_validation_bpc,
        "training_duration_seconds": training_duration_seconds,
        "training_args": {
            "seed": args.seed,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "grad_accum_steps": args.grad_accum_steps,
            "learning_rate": args.learning_rate,
            "weight_decay": args.weight_decay,
            "grad_clip": args.grad_clip,
            "warmup_ratio": args.warmup_ratio,
            "min_lr_ratio": args.min_lr_ratio,
            "dropout": args.dropout,
            "early_stopping_patience": args.early_stopping_patience,
            "max_train_samples": args.max_train_samples,
            "max_valid_samples": args.max_valid_samples,
            "final_full_corpus_training": args.final_full_corpus_training,
        },
    }
    torch.save(checkpoint_payload, save_path)

    print(f"Saved best model checkpoint to {save_path}")
    if args.final_full_corpus_training:
        print(
            f"Final full-corpus checkpoint saved from epoch {best_epoch}. "
            "No held-out validation set was used."
        )
    else:
        print(
            f"Best validation loss={best_validation_loss:.4f}, "
            f"best validation perplexity={best_validation_perplexity:.2f}, "
            f"best validation bpc={best_validation_bpc:.4f}, "
            f"best epoch={best_epoch}"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train a model on the given dataset.")
    parser.add_argument(
        "--train_path", type=str, required=True, help="Path to the train dataset"
    )
    parser.add_argument(
        "--valid_path", type=str, required=True, help="Path to the valid dataset"
    )
    parser.add_argument(
        "--tokenizer_path", type=str, required=True, help="Path to the tokenizer"
    )
    parser.add_argument(
        "--output_model_path",
        type=str,
        default="checkpoints",
        help="Directory or file path where the best checkpoint will be saved",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch_size", type=int, default=48)
    parser.add_argument("--grad_accum_steps", type=int, default=2)
    parser.add_argument("--learning_rate", type=float, default=2.5e-4)
    parser.add_argument("--weight_decay", type=float, default=0.015)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--warmup_ratio", type=float, default=0.1)
    parser.add_argument("--min_lr_ratio", type=float, default=0.02)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--early_stopping_patience", type=int, default=8)
    parser.add_argument("--d_model", type=int, default=256)
    parser.add_argument("--n_heads", type=int, default=8)
    parser.add_argument("--d_head", type=int, default=32)
    parser.add_argument("--n_layers", type=int, default=6)
    parser.add_argument(
        "--mode",
        type=str,
        default="standard",
        choices=["standard", "tanh-clipped"],
    )
    parser.add_argument("--tau", type=float, default=1.5)
    parser.add_argument("--max_train_samples", type=int, default=None)
    parser.add_argument("--max_valid_samples", type=int, default=None)
    parser.add_argument(
        "--final_full_corpus_training",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "When enabled, train on tokenizer_corpus.txt + train.txt + valid.txt "
            "and save the final epoch checkpoint."
        ),
    )

    parsed_args = parser.parse_args()
    main(parsed_args)
