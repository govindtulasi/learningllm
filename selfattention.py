import torch
import torch.nn as nn


class SelfAttention(nn.Module):
    def __init__(self, d_model, d_k):
        super().__init__()
        self.d_k = d_k
        self.query = nn.Linear(d_model,d_k)
        self.key = nn.Linear(d_model,d_k)
        self.value = nn.Linear(d_model,d_k)

    def forward(self, x,padding_mask= None, return_weights=False):
        Q = self.query(x)
        K = self.key(x)
        V = self.value(x)

        scores = Q @ K.transpose(-2, -1) / (self.d_k ** 0.5)
        if padding_mask is not None:
            mask = padding_mask[:, None, :]
            scores = scores.masked_fill(~mask, float("-inf"))
        attention_weights = torch.nan_to_num(torch.softmax(scores, dim= -1), nan=0.0)
        output = attention_weights @ V
        if padding_mask is not None:
            output = output * padding_mask[:, :, None]

        if return_weights:
             return output, attention_weights
        return output

