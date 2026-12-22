import torch.nn as nn


class FeedForward(nn.Module):
    """Position-wise MLP sublayer (`n_embd -> expansion*n_embd -> n_embd`)."""

    def __init__(self, n_embd, dropout, activation="relu", expansion=4):
        super().__init__()
        act_layer = nn.GELU() if str(activation).lower() == "gelu" else nn.ReLU()
        self.net = nn.Sequential(
            nn.Linear(n_embd, expansion * n_embd),
            act_layer,
            nn.Linear(expansion * n_embd, n_embd),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)

