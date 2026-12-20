import torch
import torch.nn as nn


class SelfAttention(nn.Module):
    def __init__(self, d_model, d_k):
        super().__init__()
        self.d_k = d_k
        self.query = nn.Linear(d_model,d_k)
        self.key = nn.Linear(d_model,d_k)
        self.value = nn.Linear(d_model,d_k)

    def forward(self, x, return_weights=False):
        Q = self.query(x)
        K = self.key(x)
        V = self.value(x)

        scores = Q @ K.transpose(-2, -1) / (self.d_k ** 0.5)
        attention_weights = torch.softmax(scores, dim= -1)
        output = attention_weights @ V
        if return_weights:
             return output, attention_weights
        return output

