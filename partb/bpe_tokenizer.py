import json
import os
from collections import Counter


class BPETokenizer:
    DEFAULT_SPECIAL_TOKENS = ["<|PAD|>", "<|UNK|>", "<|SOS|>", "<|EOS|>"]

    def __init__(self, vocab_size=None, special_tokens=None):
        if vocab_size is None:
            self.vocab_size = 0
        else:
            self.vocab_size = int(vocab_size)
            if self.vocab_size <= 0:
                raise ValueError("vocab_size must be a positive integer")

        if special_tokens is None:
            special_tokens = list(self.DEFAULT_SPECIAL_TOKENS)
        else:
            special_tokens = list(special_tokens)

        if len(set(special_tokens)) != len(special_tokens):
            raise ValueError("special_tokens must be unique")

        if "<|UNK|>" not in special_tokens:
            raise ValueError("special_tokens must include <|UNK|>")

        self.special_tokens = special_tokens
        self.special_token_set = set(self.special_tokens)
        self.pad_token = "<|PAD|>" if "<|PAD|>" in self.special_token_set else None
        self.unk_token = "<|UNK|>"
        self.sos_token = "<|SOS|>" if "<|SOS|>" in self.special_token_set else None
        self.eos_token = "<|EOS|>" if "<|EOS|>" in self.special_token_set else None

        self.token_to_id = {}
        self.id_to_token = {}
        self.merges = []
        self.merge_ranks = {}
        self.base_characters = set()
        self.segment_frequencies = Counter()
        self._reset_vocabulary_with_special_tokens()

    def _reset_vocabulary_with_special_tokens(self):
        self.token_to_id = {}
        self.id_to_token = {}
        for token in self.special_tokens:
            token_id = len(self.token_to_id)
            self.token_to_id[token] = token_id
            self.id_to_token[token_id] = token

    def _add_token_to_vocab(self, token):
        if token not in self.token_to_id:
            token_id = len(self.token_to_id)
            self.token_to_id[token] = token_id
            self.id_to_token[token_id] = token

    def _split_text_into_segments(self, text):
        if text == "":
            return []
        segments = []
        idx = 0
        pending_whitespace = ""
        ordered_special_tokens = sorted(self.special_tokens, key=len, reverse=True)
        while idx < len(text):
            matched_special_token = None
            for token in ordered_special_tokens:
                if text.startswith(token, idx):
                    matched_special_token = token
                    break

            if matched_special_token is not None:
                if pending_whitespace:
                    segments.append(pending_whitespace)
                    pending_whitespace = ""
                segments.append(matched_special_token)
                idx += len(matched_special_token)
                continue

            if text[idx].isspace():
                end = idx + 1
                while end < len(text) and text[end].isspace():
                    end += 1
                pending_whitespace += text[idx:end]
                idx = end
                continue

            end = idx + 1
            while end < len(text):
                if text[end].isspace():
                    break

                special_token_starts = False
                for token in ordered_special_tokens:
                    if text.startswith(token, end):
                        special_token_starts = True
                        break

                if special_token_starts:
                    break

                end += 1

            segments.append(pending_whitespace + text[idx:end])
            pending_whitespace = ""
            idx = end

        if pending_whitespace:
            segments.append(pending_whitespace)

        return segments

    def _segment_to_initial_tokens(self, segment):
        if segment in self.special_token_set:
            return (segment,)
        return tuple(segment)

    def _segment_to_encoding_tokens(self, segment):
        if segment in self.special_token_set:
            return (segment,)
        return tuple(
            character if character in self.base_characters else self.unk_token
            for character in segment
        )

    def _resolve_tokenizer_path(self, filepath):
        filepath = os.fspath(filepath)
        if os.path.isdir(filepath):
            return os.path.join(filepath, "tokenizer.json")

        if filepath.endswith(os.sep):
            os.makedirs(filepath, exist_ok=True)
            return os.path.join(filepath, "tokenizer.json")

        _, extension = os.path.splitext(filepath)
        if extension:
            parent_dir = os.path.dirname(filepath)
            if parent_dir:
                os.makedirs(parent_dir, exist_ok=True)
            return filepath

        os.makedirs(filepath, exist_ok=True)
        return os.path.join(filepath, "tokenizer.json")

    def _resolve_existing_tokenizer_path(self, filepath):
        filepath = os.fspath(filepath)
        if os.path.isdir(filepath):
            return os.path.join(filepath, "tokenizer.json")
        return filepath

    def _select_best_pair(self, digram_stats):
        if not digram_stats:
            return None
        best_pair, _ = min(digram_stats.items(), key=lambda item: (-item[1], item[0]))
        return best_pair

    def _atomic_merge_step(self, word_list, pair, new_token):
        merged_word = []
        idx = 0
        while idx < len(word_list):
            if (
                idx + 1 < len(word_list)
                and word_list[idx] == pair[0]
                and word_list[idx + 1] == pair[1]
            ):
                merged_word.append(new_token)
                idx += 2
            else:
                merged_word.append(word_list[idx])
                idx += 1
        return tuple(merged_word)

    def train(self, corpus):
        if self.vocab_size <= 0:
            raise ValueError("vocab_size must be set to a positive integer before training")
        if not isinstance(corpus, list):
            raise TypeError("corpus must be a list of strings")
        if any(not isinstance(text, str) for text in corpus):
            raise TypeError("corpus must contain only strings")

        self._reset_vocabulary_with_special_tokens()
        self.merges = []
        self.merge_ranks = {}
        self.base_characters = set()
        self.segment_frequencies = Counter()

        for text in corpus:
            self.base_characters.update(text)
            for segment in self._split_text_into_segments(text):
                token_tuple = self._segment_to_initial_tokens(segment)
                if token_tuple:
                    self.segment_frequencies[token_tuple] += 1

        for character in sorted(self.base_characters):
            if character not in self.special_token_set:
                self._add_token_to_vocab(character)

        # Build reverse index: pair -> set of word_list tuples containing that pair.
        from collections import defaultdict
        pair_to_words = defaultdict(set)
        digram_stats = Counter()
        for word_list in self.segment_frequencies:
            for idx in range(len(word_list) - 1):
                pair = (word_list[idx], word_list[idx + 1])
                digram_stats[pair] += self.segment_frequencies[word_list]
                pair_to_words[pair].add(word_list)

        # Begin iterative vocabulary construction.
        while len(self.token_to_id) < self.vocab_size:
            best_pair = self._select_best_pair(digram_stats)
            if best_pair is None:
                break
            if digram_stats.get(best_pair, 0) < 5:
                break

            new_token = "".join(best_pair)
            for word_list in list(pair_to_words.get(best_pair, ())):
                frequency = self.segment_frequencies.pop(word_list, 0)
                if not frequency:
                    continue
                merged = self._atomic_merge_step(word_list, best_pair, new_token)
                self.segment_frequencies[merged] += frequency
                for idx in range(len(word_list) - 1):
                    p = (word_list[idx], word_list[idx + 1])
                    digram_stats[p] -= frequency
                    pair_to_words[p].discard(word_list)
                for idx in range(len(merged) - 1):
                    p = (merged[idx], merged[idx + 1])
                    digram_stats[p] += frequency
                    pair_to_words[p].add(merged)
            digram_stats.pop(best_pair, None)
            pair_to_words.pop(best_pair, None)
            self.merges.append(best_pair)
            self.merge_ranks[best_pair] = len(self.merges) - 1
            self._add_token_to_vocab(new_token)

    def encode(self, text):
        if not isinstance(text, str):
            raise TypeError("text must be a string")

        # Begin encoding the user given input text.
        token_ids = []
        add_eos_token = self.eos_token is not None and self.eos_token in self.token_to_id
        for segment in self._split_text_into_segments(text):
            token_sequence = self._segment_to_encoding_tokens(segment)
            if not token_sequence:
                continue

            if segment not in self.special_token_set:
                token_sequence = list(token_sequence)
                while len(token_sequence) >= 2:
                    best_rank = len(self.merges)
                    best_idx = -1
                    for i in range(len(token_sequence) - 1):
                        pair = (token_sequence[i], token_sequence[i + 1])
                        rank = self.merge_ranks.get(pair)
                        if rank is not None and rank < best_rank:
                            best_rank = rank
                            best_idx = i
                    if best_idx == -1:
                        break
                    best_pair = (token_sequence[best_idx], token_sequence[best_idx + 1])
                    merged_token = best_pair[0] + best_pair[1]
                    token_sequence = self._atomic_merge_step(tuple(token_sequence), best_pair, merged_token)
                token_sequence = tuple(token_sequence)

            for token in token_sequence:
                token_ids.append(self.token_to_id.get(token, self.get_unk_id()))

        if add_eos_token:
            token_ids.append(self.token_to_id[self.eos_token])

        return token_ids

    def decode(self, token_ids):
        # Begin decoding the user given input text.
        reconstructed_tokens = []
        removable_special_tokens = {
            token
            for token in (self.pad_token, self.sos_token, self.eos_token)
            if token is not None
        }
        for token_id in token_ids:
            token = self.id_to_token.get(int(token_id), self.unk_token)
            if token in removable_special_tokens:
                continue
            reconstructed_tokens.append(token)
        return "".join(reconstructed_tokens)

    def save(self, filepath):
        save_path = self._resolve_tokenizer_path(filepath)
        payload = {
            "vocab_size": len(self.token_to_id),
            "requested_vocab_size": self.vocab_size,
            "special_tokens": self.special_tokens,
            "token_to_id": self.token_to_id,
            "merges": [list(pair) for pair in self.merges],
            "base_characters": sorted(self.base_characters),
        }
        with open(save_path, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)

    def load(self, filepath):
        load_path = self._resolve_existing_tokenizer_path(filepath)
        with open(load_path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)

        self.vocab_size = int(payload["vocab_size"])
        self.requested_vocab_size = int(
            payload.get("requested_vocab_size", self.vocab_size)
        )
        self.special_tokens = list(payload["special_tokens"])
        self.special_token_set = set(self.special_tokens)
        self.pad_token = "<|PAD|>" if "<|PAD|>" in self.special_token_set else None
        self.unk_token = "<|UNK|>"
        self.sos_token = "<|SOS|>" if "<|SOS|>" in self.special_token_set else None
        self.eos_token = "<|EOS|>" if "<|EOS|>" in self.special_token_set else None

        self.token_to_id = {
            token: int(token_id) for token, token_id in payload["token_to_id"].items()
        }
        self.id_to_token = {
            token_id: token for token, token_id in self.token_to_id.items()
        }
        self.merges = [tuple(pair) for pair in payload["merges"]]
        self.merge_ranks = {pair: idx for idx, pair in enumerate(self.merges)}
        self.base_characters = set(payload["base_characters"])
        self.segment_frequencies = Counter()
        return self

    def get_vocab_size(self):
        return len(self.token_to_id)

    def get_unk_id(self):
        return self.token_to_id[self.unk_token]
