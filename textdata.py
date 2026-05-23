"""
Text batches for calibrating and evaluating the pretrained model.

Provides random fixed-length token windows from a text file, using the GPT-2
BPE tokenizer (tiktoken). Exposes sample_batch(batch_size) -> (x, y) with the
standard next-token shift, so it plugs directly into calibrate_lowrank() and
the experiment driver.
"""
import numpy as np
import tiktoken
import torch


class TextData:
    def __init__(self, path: str, seq_len: int, device: str = "cpu", seed: int = 0):
        enc = tiktoken.get_encoding("gpt2")
        with open(path, "r") as f:
            toks = enc.encode(f.read())
        self.tokens = torch.tensor(toks, dtype=torch.long)
        assert len(self.tokens) > seq_len + 1, "text too short for this seq_len"
        self.seq_len = seq_len
        self.device = device
        self.vocab_size = enc.n_vocab
        self.rng = np.random.default_rng(seed)

    def sample_batch(self, batch_size: int):
        L = self.seq_len
        max_start = len(self.tokens) - L - 1
        starts = self.rng.integers(0, max_start, size=batch_size)
        x = torch.stack([self.tokens[s : s + L] for s in starts]).to(self.device)
        y = torch.stack([self.tokens[s + 1 : s + 1 + L] for s in starts]).to(self.device)
        return x, y
