import os

import torch

from partb.bpe_tokenizer import BPETokenizer
from parta.model import TrainableLanguageModel, collate_fn, load_model

print("This script checks whether your model and tokenizer are compatible with the expected format for the assignment.")
print("Make sure to implement the load_model_and_tokenizer function to load your trained model and tokenizer from the checkpoint directory, and ensure that your model and tokenizer are compatible with the check_format function.")

def load_model_and_tokenizer(model_path, tokenizer_path):
    """
    CHANGE THIS FUNCTION TO LOAD YOUR TRAINED MODEL AND TOKENIZER FROM THE CHECKPOINT DIRECTORY.
    """
    def resolve_checkpoint_path(path):
        path = os.fspath(path)
        if os.path.isdir(path):
            for candidate_name in ("best_model.pt", "model.pt", "checkpoint.pt"):
                candidate_path = os.path.join(path, candidate_name)
                if os.path.exists(candidate_path):
                    return candidate_path
            raise FileNotFoundError(
                f"Could not find a supported checkpoint file inside directory: {path}"
            )
        return path

    checkpoint_path = resolve_checkpoint_path(model_path)
    checkpoint = torch.load(checkpoint_path, map_location="cpu")

    tokenizer = BPETokenizer()
    tokenizer.load(tokenizer_path)

    if not isinstance(checkpoint, dict):
        raise TypeError("Model checkpoint must be a dictionary.")

    if "model_config" in checkpoint and "model_state_dict" in checkpoint:
        model = TrainableLanguageModel(checkpoint["model_config"])
        model.load_state_dict(checkpoint["model_state_dict"], strict=False)
        return model, tokenizer

    if "W_vocab" in checkpoint:
        vocab_size = tokenizer.get_vocab_size()
        d_model = checkpoint["W_vocab"].shape[1]
        gamma_keys = [
            key for key in checkpoint
            if key.startswith("gamma_") and key.endswith("_1")
        ]
        q_keys = [key for key in checkpoint if key.startswith("W_") and "_Q_" in key]
        if not q_keys:
            raise KeyError("Could not infer attention dimensions from checkpoint.")

        sample_q = checkpoint[q_keys[0]]
        n_layers = len(gamma_keys)
        n_heads = sum(1 for key in q_keys if key.startswith("W_1_Q_"))
        d_head = min(sample_q.shape)
        inferred_mode = "tanh-clipped" if "tau" in checkpoint else "standard"
        config = {
            "vocab_size": vocab_size,
            "d_model": d_model,
            "n_heads": n_heads,
            "d_head": d_head,
            "n_layers": n_layers,
            "mode": inferred_mode,
            "tau": float(checkpoint.get("tau", 1.0)),
        }
        model = load_model(config=config, weights=checkpoint)
        return model, tokenizer

    raise KeyError(
        "Unsupported checkpoint format. Expected either "
        "{model_config, model_state_dict} or a Part A-style weight dictionary."
    )


def check_format(model, tokenizer, texts):
    """
    Hands-off. This function checks whether your model, tokenizer and collate_fn are compatible with the expected format for the assignment.
    YOU ARE NOT ALLOWED TO CHANGE THIS FUNCTION. Make sure your model and tokenizer are compatible with this function.
    """

    if torch.cuda.is_available():
        device = torch.device('cuda')
    else:
        device = torch.device('cpu')

    model.to(device)
    model.eval()

    input_ids = [tokenizer.encode(text) for text in texts]
    assert all(isinstance(ids, list) for ids in input_ids), "Tokenizer encode method should return a list of token IDs for each input text."
    attention_masks = [[1] * len(ids) for ids in input_ids]
    input_ids = [torch.tensor(ids) for ids in input_ids]
    attention_masks = [torch.tensor(mask) for mask in attention_masks]
    batch = {'input_ids': input_ids, 'attention_mask': attention_masks}
    padded_batch = collate_fn(batch)
    assert 'input_ids' in padded_batch and 'attention_mask' in padded_batch, "Collate function should return a dictionary with 'input_ids' and 'attention_mask'."
    assert padded_batch['input_ids'].shape[0] == len(texts), "Batch size should match the number of input texts."
    assert padded_batch['input_ids'].shape[1] == max(len(ids) for ids in input_ids), "Sequence length should match the longest input text after padding."
    assert padded_batch['input_ids'].shape == padded_batch['attention_mask'].shape, "Input IDs and attention mask should have the same shape."
    assert isinstance(padded_batch['input_ids'], torch.Tensor), "Collate function should return input IDs as a PyTorch tensor."
    assert isinstance(padded_batch['attention_mask'], torch.Tensor), "Collate function should return attention mask as a PyTorch tensor."

    padded_input_ids = padded_batch['input_ids'].to(device)
    padded_attention_mask = padded_batch['attention_mask'].to(device)

    with torch.no_grad():
        logits = model(padded_input_ids, padded_attention_mask)
        assert isinstance(logits, torch.Tensor), "Model should return logits as a PyTorch tensor."
        assert logits.shape[0] == len(texts), "Logits batch size should match the number of input texts."
        assert logits.shape[1] == max(len(ids) for ids in input_ids), "Logits sequence length should match the longest input text after padding."
        assert logits.shape[2] == tokenizer.get_vocab_size(), "Logits vocabulary size should match the tokenizer's vocabulary size."


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Check model and tokenizer format")
    parser.add_argument('--model_path', type=str, required=True, help='Path to the model checkpoint directory')
    parser.add_argument('--tokenizer_path', type=str, required=True, help='Path to the tokenizer checkpoint directory')
    args = parser.parse_args()

    model, tokenizer = load_model_and_tokenizer(args.model_path, args.tokenizer_path)

    # Example texts to check format
    texts = [
        "यह एक परीक्षण है।",
        "मॉडल और टोकनाइज़र का प्रारूप सही होना चाहिए।",
        "यह सुनिश्चित करें कि सब कुछ अपेक्षित प्रारूप के अनुरूप है।"
    ]

    check_format(model, tokenizer, texts)
    print("Model and tokenizer format check passed successfully!")
