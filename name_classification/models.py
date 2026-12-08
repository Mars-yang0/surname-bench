"""Shared character inputs and recurrent classifiers."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence

PAD, UNK = 0, 1


@dataclass(frozen=True)
class ModelShape:
    embedding: int = 32
    hidden: int = 64


def make_vocabulary(names) -> dict:
    return {char: i for i, char in enumerate(sorted(set("".join(names))), start=2)}


def encode(name: str, vocabulary: dict) -> torch.Tensor:
    return torch.tensor([vocabulary.get(char, UNK) for char in name], dtype=torch.long)


def collate(batch):
    sequences, targets = zip(*batch)
    lengths = torch.tensor([len(sequence) for sequence in sequences], dtype=torch.long)
    return pad_sequence(sequences, batch_first=True, padding_value=PAD), lengths, torch.tensor(targets)


class CharacterClassifier(nn.Module):
    def __init__(self, kind: str, vocabulary_size: int, classes: int, shape: ModelShape):
        super().__init__()
        self.embedding = nn.Embedding(vocabulary_size, shape.embedding, padding_idx=PAD)
        layer = {"rnn": nn.RNN, "gru": nn.GRU}[kind]
        self.recurrent = layer(shape.embedding, shape.hidden, batch_first=True)
        self.output = nn.Linear(shape.hidden, classes)

    def forward(self, tokens, lengths):
        states, _ = self.recurrent(self.embedding(tokens))
        rows = torch.arange(tokens.size(0), device=tokens.device)
        return self.output(states[rows, lengths - 1])
