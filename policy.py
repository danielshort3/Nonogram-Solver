"""Shared inference architecture for the published 5x5 policy."""
import torch
from torch import nn


class Clues(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(6, 16)
        self.positional_encoding = nn.Parameter(torch.zeros(1, 15, 16))
        self.transformer = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(16, 2, batch_first=True), 1
        )

    def forward(self, x):
        return self.transformer(self.embedding(x) + self.positional_encoding).mean(1)


class Policy(nn.Module):
    """Names and dimensions match every tensor in the migrated checkpoint."""
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 4, 3, padding=1)
        self.conv2 = nn.Conv2d(4, 8, 3, padding=1)
        self.fc1 = nn.Linear(200, 16)
        self.row_trans = Clues()
        self.col_trans = Clues()
        self.fc2 = nn.Linear(48, 32)
        self.fc3 = nn.Linear(32, 50)

    def forward(self, state, rows, columns):
        x = self.conv1(state.view(-1, 1, 5, 5)).relu()
        x = self.conv2(x).relu().flatten(1)
        fused = torch.cat([self.fc1(x).relu(), rows, columns], dim=1)
        return self.fc3(self.fc2(fused).relu()).view(-1, 25, 2)

    def choose(self, states, rows, columns):
        logits = self(states, rows, columns)
        logits.masked_fill_(states.unsqueeze(-1) != -1, -torch.inf)
        return logits.flatten(1).argmax(1)
