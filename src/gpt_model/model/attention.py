import torch
import torch.nn as nn
from torch.nn import functional as F


class Head(nn.Module):
    """Single causal scaled dot-product self-attention head."""

    def __init__(self, head_size, n_embd, block_size, dropout):
        super().__init__()
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        self.register_buffer("tril", torch.tril(torch.ones(block_size, block_size)))
        self.dropout = nn.Dropout(dropout)
        self.last_attn = None

    def forward(self, x):
        _, T, _ = x.shape
        if T > self.tril.shape[0]:
            raise ValueError(f"Sequence length {T} exceeds causal mask block_size {self.tril.shape[0]}")
        k = self.key(x)
        q = self.query(x)
        wei = q @ k.transpose(-2, -1) * (k.shape[-1] ** -0.5)
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float("-inf"))
        probs = F.softmax(wei, dim=-1)
        self.last_attn = probs.detach()
        wei = self.dropout(probs)
        v = self.value(x)
        return wei @ v


class MultiHeadAttention(nn.Module):
    """Parallel causal multi-head self-attention with output linear projection."""

    def __init__(self, num_heads, head_size, n_embd, block_size, dropout):
        super().__init__()
        if head_size * num_heads != n_embd:
            raise ValueError(f"head_size ({head_size}) * num_heads ({num_heads}) must equal n_embd ({n_embd})")
        self.heads = nn.ModuleList([Head(head_size, n_embd, block_size, dropout) for _ in range(num_heads)])
        self.proj = nn.Linear(head_size * num_heads, n_embd)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        return self.dropout(self.proj(out))

    def attention_maps(self):
        """Return the latest `(B, T, T)` attention weights per head if a forward pass has run."""
        return [h.last_attn for h in self.heads if h.last_attn is not None]

