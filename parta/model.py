import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence
from typing import Any, Dict, List


def safe_softmax(tensor: torch.Tensor, dim: int) -> torch.Tensor:
    return torch.softmax(tensor, dim=dim)


class LanguageModel(nn.Module):
    """
    This is a stub class for the assignment.
    Feel free to change the function signatures (including that of __init__, forward) as you need them.
    """

    def __init__(self, config: Dict[str, Any]):
        """
        Build the LanguageModel based on the config.
        """
        super().__init__()
        self.config = config
        self.vocab_size = int(config["vocab_size"])
        self.d_model = int(config["d_model"])
        self.n_heads = int(config["n_heads"])
        self.d_head = int(config["d_head"])
        self.n_layers = int(config["n_layers"])
        self.mode = str(config.get("mode", "standard"))
        self.tau = float(config.get("tau", 1.0))
        if self.d_model != self.n_heads * self.d_head:
            raise ValueError(
                f"Invalid config: d_model={self.d_model} must equal n_heads*d_head={self.n_heads * self.d_head}"
            )
        if self.mode not in {"standard", "tanh-clipped"}:
            raise ValueError(f"Unsupported mode: {self.mode}")

        # Step 1: input encoding via vocabulary embedding matrix W_vocab.
        self.token_embedding = nn.Embedding(
            num_embeddings=self.vocab_size,
            embedding_dim=self.d_model,
        )

    def _build_sinusoidal_positional_encoding(
        self, seq_len: int, device: torch.device, dtype: torch.dtype
    ) -> torch.Tensor:
        """
        Build sinusoidal positional encoding of shape (1, seq_len, d_model).
        Result is cached as a buffer and sliced/extended as needed.
        """
        cached = self._buffers.get("_pe_cache")
        if cached is not None and cached.shape[1] >= seq_len and cached.device == device and cached.dtype == dtype:
            return cached[:, :seq_len, :]

        max_len = max(seq_len, cached.shape[1] if cached is not None else 0)
        positions = torch.arange(max_len, device=device, dtype=dtype).unsqueeze(1)
        even_dims = torch.arange(0, self.d_model, 2, device=device, dtype=dtype)
        denom = torch.pow(torch.tensor(10000.0, device=device, dtype=dtype), even_dims / self.d_model)
        angles = positions / denom

        pe = torch.zeros(max_len, self.d_model, device=device, dtype=dtype)
        pe[:, 0::2] = torch.sin(angles)
        pe[:, 1::2] = torch.cos(angles[:, : pe[:, 1::2].shape[1]])
        pe = pe.unsqueeze(0)
        self._set_or_register_buffer("_pe_cache", pe)
        return pe[:, :seq_len, :]

    def _set_or_register_buffer(self, name: str, tensor: torch.Tensor) -> None:
        if name in self._buffers:
            self._buffers[name] = tensor
        else:
            self.register_buffer(name, tensor)

    def _build_causal_mask(self, seq_len: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        # In S = QK^T, i indexes query rows and j indexes key columns.
        # Allow only j <= i (causal + self), and mask future positions j > i.
        keep = torch.tril(torch.ones(seq_len, seq_len, device=device, dtype=torch.bool))
        mask = torch.zeros(seq_len, seq_len, device=device, dtype=dtype)
        mask = mask.masked_fill(~keep, float("-inf"))
        return mask.unsqueeze(0).unsqueeze(0)

    def _combine_head_projections(self, head_weights: torch.Tensor) -> torch.Tensor:
        # head_weights: (H, d_head, d_model) -> cat along dim=0 -> (d_model, d_model) row-block form
        return head_weights.reshape(self.d_model, self.d_model)

    def _multi_head_attention(
        self,
        x: torch.Tensor,
        layer_idx: int,
        attn_bias: torch.Tensor,
    ) -> torch.Tensor:
        bsz, seq_len, _ = x.shape

        # Single fused matmul for Q, K, V (3x faster than 3 separate projections).
        qkv = x @ self.w_qkv[layer_idx]          # (B, T, 3*d_model)
        q_prime, k_prime, v_prime = qkv.chunk(3, dim=-1)  # each (B, T, d_model)

        q = q_prime.view(bsz, seq_len, self.n_heads, self.d_head).permute(0, 2, 1, 3)
        k = k_prime.view(bsz, seq_len, self.n_heads, self.d_head).permute(0, 2, 1, 3)
        v = v_prime.view(bsz, seq_len, self.n_heads, self.d_head).permute(0, 2, 1, 3)

        if self.mode == "tanh-clipped":
            # Tanh-clipped mode: apply tau*tanh before mask+softmax.
            scores = torch.matmul(q, k.transpose(-2, -1)) / (self.d_head ** 0.5)
            scores = self.tau * torch.tanh(scores)
            scores = scores + attn_bias
            attn = safe_softmax(scores, dim=-1)
            head_out = torch.matmul(attn, v)
        else:
            # Standard mode: use fused scaled-dot-product-attention kernel.
            head_out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias)

        merged = head_out.permute(0, 2, 1, 3).contiguous().view(bsz, seq_len, self.d_model)
        return merged @ self.w_o[layer_idx]  # (B, T, d_model)

    def set_weights(self, weights: Dict[str, Any]):
        """
        Set the model's weights based on the provided dictionary.
        The weights dictionary will contain all necessary parameters to initialize the model's layers.
        You should ensure that the weights are correctly assigned to the corresponding layers in your model.

        Parameters:
            - weights: A dictionary containing the model's weights. The structure of this dictionary will depend on how you design your model.
        """
        # Step 1: load only W_vocab needed by token embedding.
        if "W_vocab" not in weights:
            raise KeyError("Missing required weight key: W_vocab")

        w_vocab = weights["W_vocab"]
        if not isinstance(w_vocab, torch.Tensor):
            raise TypeError("weights['W_vocab'] must be a torch.Tensor")
        expected_shape = (self.vocab_size, self.d_model)
        expected_transposed_shape = (self.d_model, self.vocab_size)
        if tuple(w_vocab.shape) == expected_shape:
            embedding_weight = w_vocab
        elif tuple(w_vocab.shape) == expected_transposed_shape:
            embedding_weight = w_vocab.transpose(0, 1)
        else:
            raise ValueError(
                "W_vocab shape mismatch. "
                f"Expected {expected_shape} or {expected_transposed_shape}, got {tuple(w_vocab.shape)}"
            )

        with torch.no_grad():
            self.token_embedding.weight.copy_(
                embedding_weight.to(self.token_embedding.weight.dtype)
            )

        # Load transformer block weights for Step 3.
        def _to_dhead_dmodel(t: torch.Tensor, name: str) -> torch.Tensor:
            # Keep raw (d_head, d_model) shape for row-block cat approach
            if tuple(t.shape) == (self.d_head, self.d_model):
                return t
            if tuple(t.shape) == (self.d_model, self.d_head):
                return t.transpose(0, 1)
            raise ValueError(
                f"{name} shape mismatch. Expected {(self.d_head, self.d_model)} "
                f"or {(self.d_model, self.d_head)}, got {tuple(t.shape)}"
            )

        w_qkv_layers = []
        w_o_layers = []
        w_up_layers, b_up_layers = [], []
        w_down_layers, b_down_layers = [], []
        gamma_1_layers, beta_1_layers = [], []
        gamma_2_layers, beta_2_layers = [], []

        for layer in range(1, self.n_layers + 1):
            q_heads, k_heads, v_heads = [], [], []
            for head in range(1, self.n_heads + 1):
                q_heads.append(_to_dhead_dmodel(weights[f"W_{layer}_Q_{head}"], f"W_{layer}_Q_{head}"))
                k_heads.append(_to_dhead_dmodel(weights[f"W_{layer}_K_{head}"], f"W_{layer}_K_{head}"))
                v_heads.append(_to_dhead_dmodel(weights[f"W_{layer}_V_{head}"], f"W_{layer}_V_{head}"))

            # Pre-combine Q, K, V into a single (d_model, 3*d_model) projection matrix.
            # Each head stack has shape (H, d_head, d_model); reshape to (d_model, d_model).
            W_Q = torch.stack(q_heads, dim=0).reshape(self.d_model, self.d_model)
            W_K = torch.stack(k_heads, dim=0).reshape(self.d_model, self.d_model)
            W_V = torch.stack(v_heads, dim=0).reshape(self.d_model, self.d_model)
            w_qkv_layers.append(torch.cat([W_Q, W_K, W_V], dim=1).contiguous())  # (d_model, 3*d_model)

            w_o = weights[f"W_{layer}_O"]
            expected_o_shape = (self.d_model, self.d_model)
            if tuple(w_o.shape) != expected_o_shape:
                raise ValueError(
                    f"W_{layer}_O shape mismatch. Expected {expected_o_shape}, "
                    f"got {tuple(w_o.shape)}"
                )
            # W_O is used as-is (no transpose needed).
            w_o_layers.append(w_o)

            # Handle W_up: expected shape (d_model, 4*d_model)
            w_up = weights[f"W_{layer}_up"]
            expected_up_shape = (self.d_model, 4 * self.d_model)
            transposed_up_shape = (4 * self.d_model, self.d_model)
            if tuple(w_up.shape) == expected_up_shape:
                w_up_layers.append(w_up)
            elif tuple(w_up.shape) == transposed_up_shape:
                w_up_layers.append(w_up.transpose(0, 1))
            else:
                raise ValueError(
                    f"W_{layer}_up shape mismatch. Expected {expected_up_shape} "
                    f"or {transposed_up_shape}, got {tuple(w_up.shape)}"
                )
            b_up_layers.append(weights[f"b_{layer}_up"])      # (4*d_model,)

            # Handle W_down: expected shape (4*d_model, d_model)
            w_down = weights[f"W_{layer}_down"]
            expected_down_shape = (4 * self.d_model, self.d_model)
            transposed_down_shape = (self.d_model, 4 * self.d_model)
            if tuple(w_down.shape) == expected_down_shape:
                w_down_layers.append(w_down)
            elif tuple(w_down.shape) == transposed_down_shape:
                w_down_layers.append(w_down.transpose(0, 1))
            else:
                raise ValueError(
                    f"W_{layer}_down shape mismatch. Expected {expected_down_shape} "
                    f"or {transposed_down_shape}, got {tuple(w_down.shape)}"
                )
            b_down_layers.append(weights[f"b_{layer}_down"])  # (d_model,)

            gamma_1_layers.append(weights[f"gamma_{layer}_1"])  # (d_model,)
            beta_1_layers.append(weights[f"beta_{layer}_1"])    # (d_model,)
            gamma_2_layers.append(weights[f"gamma_{layer}_2"])  # (d_model,)
            beta_2_layers.append(weights[f"beta_{layer}_2"])    # (d_model,)

        self._set_or_register_buffer("w_qkv", torch.stack(w_qkv_layers, dim=0))
        self._set_or_register_buffer("w_o", torch.stack(w_o_layers, dim=0))
        self._set_or_register_buffer("w_up", torch.stack(w_up_layers, dim=0))
        self._set_or_register_buffer("b_up", torch.stack(b_up_layers, dim=0))
        self._set_or_register_buffer("w_down", torch.stack(w_down_layers, dim=0))
        self._set_or_register_buffer("b_down", torch.stack(b_down_layers, dim=0))
        self._set_or_register_buffer("gamma_1", torch.stack(gamma_1_layers, dim=0))
        self._set_or_register_buffer("beta_1", torch.stack(beta_1_layers, dim=0))
        self._set_or_register_buffer("gamma_2", torch.stack(gamma_2_layers, dim=0))
        self._set_or_register_buffer("beta_2", torch.stack(beta_2_layers, dim=0))

        # Step 4/5 weights.
        self._set_or_register_buffer("gamma_final", weights["gamma_final"])
        self._set_or_register_buffer("beta_final", weights["beta_final"])
        w_devocab = weights["W_devocab"]
        expected_shape = (self.d_model, self.vocab_size)
        expected_transposed_shape = (self.vocab_size, self.d_model)
        if tuple(w_devocab.shape) == expected_shape:
            w_devocab_proj = w_devocab
        elif tuple(w_devocab.shape) == expected_transposed_shape:
            w_devocab_proj = w_devocab.transpose(0, 1)
        else:
            raise ValueError(
                "W_devocab shape mismatch. "
                f"Expected {expected_shape} or {expected_transposed_shape}, got {tuple(w_devocab.shape)}"
            )
        self._set_or_register_buffer("w_devocab", w_devocab_proj)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """
        Implement the forward pass of the model. The output should be a tensor of shape (T, |Vocab|).

        Parameters:
            - input_ids: A tensor of shape (batch_size, sequence_len) containing token IDs.
            - attention_mask: A tensor of shape (batch_size, sequence_len) containing 1s for valid tokens and 0s for padding.

        Returns:
            - A tensor of shape (batch_size, sequence_len, vocab_size) containing the logits for each token in the vocabulary.
            Logits are the raw, unnormalized scores output by the model, which can be converted to probabilities using a softmax function.
        """
        bsz, seq_len = input_ids.shape

        # Step 1: map token ids to dense embeddings using W_vocab.
        x = self.token_embedding(input_ids)  # shape: (batch_size, sequence_len, d_model)

        # Step 2: add sinusoidal positional encoding.
        pe = self._build_sinusoidal_positional_encoding(
            seq_len=seq_len, device=x.device, dtype=x.dtype
        )  # shape: (1, sequence_len, d_model)
        x = x + pe

        # Build the combined attention bias once (causal + key-padding) for all layers.
        # causal: (1, 1, T, T) — future positions get -inf
        # key_pad: (B, 1, 1, T) — padding key positions get -inf
        causal_add = self._build_causal_mask(seq_len, x.device, x.dtype)  # (1, 1, T, T)
        valid_keys = attention_mask.to(dtype=torch.bool, device=x.device)  # (B, T)
        key_pad_add = torch.zeros(bsz, 1, 1, seq_len, device=x.device, dtype=x.dtype)
        key_pad_add.masked_fill_(~valid_keys.unsqueeze(1).unsqueeze(1), float("-inf"))
        attn_bias = causal_add + key_pad_add  # (B, 1, T, T) via broadcast

        # Step 3: transformer blocks (pre-norm MHA + pre-norm FFN with residuals).
        for layer_idx in range(self.n_layers):
            x_ln1 = F.layer_norm(
                x,
                normalized_shape=(self.d_model,),
                weight=self.gamma_1[layer_idx],
                bias=self.beta_1[layer_idx],
            )
            z1 = self._multi_head_attention(x_ln1, layer_idx, attn_bias)
            x = x + z1

            x_ln2 = F.layer_norm(
                x,
                normalized_shape=(self.d_model,),
                weight=self.gamma_2[layer_idx],
                bias=self.beta_2[layer_idx],
            )
            # Implementing feed-forward logic with batching.
            z2 = x_ln2 @ self.w_up[layer_idx] + self.b_up[layer_idx]
            z2 = F.gelu(z2)
            z2 = z2 @ self.w_down[layer_idx] + self.b_down[layer_idx]
            x = x + z2

        # Step 4: final layer normalization.
        x = F.layer_norm(
            x,
            normalized_shape=(self.d_model,),
            weight=self.gamma_final,
            bias=self.beta_final,
        )

        # Step 5: language modeling head projection to vocabulary logits.
        logits = x @ self.w_devocab

        return logits


class TrainableLanguageModel(LanguageModel):
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.dropout_prob = float(config.get("dropout", 0.0))

        self.w_qkv = nn.Parameter(
            torch.empty(self.n_layers, self.d_model, 3 * self.d_model)
        )
        self.w_o = nn.Parameter(
            torch.empty(self.n_layers, self.d_model, self.d_model)
        )
        self.w_up = nn.Parameter(
            torch.empty(self.n_layers, self.d_model, 4 * self.d_model)
        )
        self.b_up = nn.Parameter(torch.zeros(self.n_layers, 4 * self.d_model))
        self.w_down = nn.Parameter(
            torch.empty(self.n_layers, 4 * self.d_model, self.d_model)
        )
        self.b_down = nn.Parameter(torch.zeros(self.n_layers, self.d_model))
        self.gamma_1 = nn.Parameter(torch.ones(self.n_layers, self.d_model))
        self.beta_1 = nn.Parameter(torch.zeros(self.n_layers, self.d_model))
        self.gamma_2 = nn.Parameter(torch.ones(self.n_layers, self.d_model))
        self.beta_2 = nn.Parameter(torch.zeros(self.n_layers, self.d_model))
        self.gamma_final = nn.Parameter(torch.ones(self.d_model))
        self.beta_final = nn.Parameter(torch.zeros(self.d_model))
        self._reset_trainable_parameters()

    def _reset_trainable_parameters(self) -> None:
        nn.init.normal_(self.token_embedding.weight, mean=0.0, std=0.02)
        residual_scale = 1.0 / math.sqrt(2.0 * self.n_layers)

        for layer_idx in range(self.n_layers):
            nn.init.xavier_uniform_(self.w_qkv[layer_idx])
            nn.init.xavier_uniform_(self.w_up[layer_idx])
            nn.init.xavier_uniform_(self.w_o[layer_idx])
            nn.init.xavier_uniform_(self.w_down[layer_idx])
            self.w_o[layer_idx].data.mul_(residual_scale)
            self.w_down[layer_idx].data.mul_(residual_scale)

    @property
    def w_devocab(self) -> torch.Tensor:
        return self.token_embedding.weight.transpose(0, 1)

    def _multi_head_attention(
        self,
        x: torch.Tensor,
        layer_idx: int,
        attn_bias: torch.Tensor,
    ) -> torch.Tensor:
        bsz, seq_len, _ = x.shape

        qkv = x @ self.w_qkv[layer_idx]
        q_prime, k_prime, v_prime = qkv.chunk(3, dim=-1)

        q = q_prime.view(bsz, seq_len, self.n_heads, self.d_head).permute(0, 2, 1, 3)
        k = k_prime.view(bsz, seq_len, self.n_heads, self.d_head).permute(0, 2, 1, 3)
        v = v_prime.view(bsz, seq_len, self.n_heads, self.d_head).permute(0, 2, 1, 3)

        scores = torch.matmul(q, k.transpose(-2, -1)) / (self.d_head ** 0.5)
        if self.mode == "tanh-clipped":
            scores = self.tau * torch.tanh(scores)
        scores = scores + attn_bias
        attn = torch.softmax(scores, dim=-1)
        if self.dropout_prob > 0.0:
            attn = F.dropout(attn, p=self.dropout_prob, training=self.training)
        head_out = torch.matmul(attn, v)

        merged = head_out.permute(0, 2, 1, 3).contiguous().view(
            bsz, seq_len, self.d_model
        )
        return merged @ self.w_o[layer_idx]

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        bsz, seq_len = input_ids.shape

        x = self.token_embedding(input_ids)
        pe = self._build_sinusoidal_positional_encoding(
            seq_len=seq_len, device=x.device, dtype=x.dtype
        )
        x = x + pe
        if self.dropout_prob > 0.0:
            x = F.dropout(x, p=self.dropout_prob, training=self.training)

        if attention_mask.ndim == 4:
            attn_bias = attention_mask.to(device=x.device, dtype=x.dtype)
        elif attention_mask.ndim == 2:
            causal_add = self._build_causal_mask(seq_len, x.device, x.dtype)
            valid_keys = attention_mask.to(dtype=torch.bool, device=x.device)
            key_pad_add = torch.zeros(bsz, 1, 1, seq_len, device=x.device, dtype=x.dtype)
            key_pad_add.masked_fill_(~valid_keys.unsqueeze(1).unsqueeze(1), float("-inf"))
            attn_bias = causal_add + key_pad_add
        else:
            raise ValueError(
                "attention_mask must have shape (batch, seq_len) or "
                "(batch, 1, seq_len, seq_len)"
            )

        for layer_idx in range(self.n_layers):
            x_ln1 = F.layer_norm(
                x,
                normalized_shape=(self.d_model,),
                weight=self.gamma_1[layer_idx],
                bias=self.beta_1[layer_idx],
            )
            z1 = self._multi_head_attention(x_ln1, layer_idx, attn_bias)
            if self.dropout_prob > 0.0:
                z1 = F.dropout(z1, p=self.dropout_prob, training=self.training)
            x = x + z1

            x_ln2 = F.layer_norm(
                x,
                normalized_shape=(self.d_model,),
                weight=self.gamma_2[layer_idx],
                bias=self.beta_2[layer_idx],
            )
            z2 = x_ln2 @ self.w_up[layer_idx] + self.b_up[layer_idx]
            z2 = F.gelu(z2)
            z2 = z2 @ self.w_down[layer_idx] + self.b_down[layer_idx]
            if self.dropout_prob > 0.0:
                z2 = F.dropout(z2, p=self.dropout_prob, training=self.training)
            x = x + z2

        x = F.layer_norm(
            x,
            normalized_shape=(self.d_model,),
            weight=self.gamma_final,
            bias=self.beta_final,
        )
        logits = x @ self.w_devocab
        return logits



def load_model(config: Dict[str, Any], weights: Dict[str, Any]):
    """
    This is a sample code. Replace with your own.
    However, DO NOT CHANGE THE SIGNATURE OF THIS FUNCTION.
    Ensure that the function inputs config and weights and outputs a nn.Module derived object.
    """

    model = LanguageModel(config)
    model.set_weights(weights)

    return model


def collate_fn(batch: Dict[str, List[torch.tensor]]) -> Dict[str, torch.Tensor]:
    """
    This is a sample code. Replace with your own.
    However, DO NOT CHANGE THE SIGNATURE OF THIS FUNCTION.
    Ensure that the function takes in a batch of data and outputs a dictionary of tensors ready to be fed into the model.
    """
    PAD_ID = 0
    input_ids = batch["input_ids"]
    attention_mask = batch["attention_mask"]

    padded_input_ids = pad_sequence(
        input_ids, batch_first=True, padding_value=PAD_ID
    )
    padded_attention_mask = pad_sequence(
        attention_mask, batch_first=True, padding_value=0
    )

    return {
        "input_ids": padded_input_ids,
        "attention_mask": padded_attention_mask,
    }
