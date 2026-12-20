"""PredicterRNN — LSTM sequence classifier for lane-change decision.

Note: referenced and modified from
https://github.com/chitianhao/lane-change-prediction-lstm

This clean rewrite fixes two defects of the original single-file script:
* the hard-coded ``input.view(-1, 25, 16)`` that conflicted with the 50-frame
  sequence length — here sequences are ``(B, T, input_dim)`` (batch-first),
  and classification uses the final timestep's hidden state;
* the per-sample training loop — replaced by batched ``DataLoader`` training.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class PredicterRNN(nn.Module):
    """Multi-layer LSTM that classifies a Feature-A sequence into 3 actions.

    Parameters
    ----------
    input_dim   : int   Feature-A width (16).
    hidden_dim  : int   LSTM hidden width.
    output_size : int   Number of classes (3: keep / left / right).
    num_layers  : int   Number of stacked LSTM layers.
    dropout     : float Dropout applied on the classifier head.
    """

    def __init__(
        self,
        input_dim: int = 16,
        hidden_dim: int = 256,
        output_size: int = 3,
        num_layers: int = 3,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers, batch_first=True)
        self.dropout_layer = nn.Dropout(p=dropout)
        self.dense1 = nn.Linear(hidden_dim, hidden_dim // 2)
        self.dense2 = nn.Linear(hidden_dim // 2, output_size)

    def forward(self, x):
        """x: (batch, seq_len, input_dim) -> log-softmax scores (batch, output_size)."""
        lstm_out, _ = self.lstm(x)              # (B, T, hidden_dim)
        last_hidden = lstm_out[:, -1, :]        # (B, hidden_dim)
        h = self.dense1(last_hidden)
        h = torch.tanh(h)
        h = self.dropout_layer(h)
        return F.log_softmax(self.dense2(h), dim=1)
