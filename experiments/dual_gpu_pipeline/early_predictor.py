"""Small residual predictor; never applied to the target's reusable hidden/KV."""

import torch
from torch import nn


class LowRankPredictor(nn.Module):
    def __init__(self, hidden_size, rank=64):
        super().__init__()
        self.hidden_size = hidden_size
        self.rank = rank
        self.down = nn.Linear(hidden_size, rank, bias=False)
        self.up = nn.Linear(rank, hidden_size, bias=True)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, hidden):
        return hidden + self.up(self.down(hidden))


def load_predictor(path, split_layer, hidden_size, device, dtype):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint["split_layer"] != split_layer or checkpoint["hidden_size"] != hidden_size:
        raise ValueError("predictor layer/hidden size does not match the target")
    predictor = LowRankPredictor(hidden_size, checkpoint["rank"])
    predictor.load_state_dict(checkpoint["state_dict"])
    return predictor.to(device=device, dtype=dtype).eval().requires_grad_(False)
