import os
from typing import List, Optional, Sequence, Tuple

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

from parta.model import TrainableLanguageModel, collate_fn
from partb.bpe_tokenizer import BPETokenizer


class NextTokenDataset(Dataset):
    def __init__(
        self,
        encoded_sequences: Sequence[torch.Tensor],
        char_counts: Sequence[int],
    ):
        self.encoded_sequences = list(encoded_sequences)
        self.char_counts = list(char_counts)

    def __len__(self) -> int:
        return len(self.encoded_sequences)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor, float]:
        sequence = self.encoded_sequences[index]
        return sequence[:-1], sequence[1:], float(self.char_counts[index])


def load_tokenizer(tokenizer_path: str) -> BPETokenizer:
    tokenizer = BPETokenizer()
    tokenizer.load(tokenizer_path)
    return tokenizer


def read_corpus_lines(
    corpus_path: str, max_samples: Optional[int] = None
) -> List[str]:
    lines = []
    with open(corpus_path, "r", encoding="utf-8") as handle:
        for line_index, line in enumerate(handle):
            if max_samples is not None and line_index >= max_samples:
                break
            lines.append(line.rstrip("\r\n"))
    return lines


def tokenize_corpus(
    corpus_lines: Sequence[str], tokenizer: BPETokenizer
) -> Tuple[List[torch.Tensor], List[int]]:
    encoded_sequences = []
    char_counts = []
    for line in corpus_lines:
        token_ids = tokenizer.encode(line)
        if len(token_ids) < 2:
            continue
        encoded_sequences.append(torch.tensor(token_ids, dtype=torch.long))
        char_counts.append(len(line))
    return encoded_sequences, char_counts


def collate_language_modeling_batch(
    batch: Sequence[Tuple[torch.Tensor, torch.Tensor, float]], pad_token_id: int
):
    input_id_tensors = [example[0] for example in batch]
    label_tensors = [example[1] for example in batch]
    char_counts = torch.tensor([example[2] for example in batch], dtype=torch.float32)

    padded_inputs = collate_fn(
        {
            "input_ids": input_id_tensors,
            "attention_mask": [torch.ones_like(tensor) for tensor in input_id_tensors],
        }
    )
    padded_labels = pad_sequence(
        label_tensors, batch_first=True, padding_value=pad_token_id
    )

    return {
        "input_ids": padded_inputs["input_ids"],
        "attention_mask": padded_inputs["attention_mask"],
        "labels": padded_labels,
        "char_counts": char_counts,
    }


def resolve_output_checkpoint_path(output_model_path: str) -> str:
    output_model_path = os.fspath(output_model_path)

    if os.path.isdir(output_model_path):
        return os.path.join(output_model_path, "best_model.pt")

    if output_model_path.endswith(os.sep):
        os.makedirs(output_model_path, exist_ok=True)
        return os.path.join(output_model_path, "best_model.pt")

    _, extension = os.path.splitext(output_model_path)
    if extension:
        parent_directory = os.path.dirname(output_model_path)
        if parent_directory:
            os.makedirs(parent_directory, exist_ok=True)
        return output_model_path

    os.makedirs(output_model_path, exist_ok=True)
    return os.path.join(output_model_path, "best_model.pt")


def clone_model_state_to_cpu(model):
    return {
        parameter_name: tensor.detach().cpu().clone()
        for parameter_name, tensor in model.state_dict().items()
    }
