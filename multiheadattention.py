import torch
import torch.nn as nn
import torch.nn.functional as F
from selfattention import SelfAttention

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads):
        super().__init__()
        assert d_model % num_heads == 0
        self.d_k = d_model // num_heads
        self.heads = nn.ModuleList([SelfAttention(d_model, self.d_k) for _ in range(num_heads)])
        self.output_layer = nn.Linear(d_model, d_model)

    def forward(self, x):
        self.head_outputs = [head(x)[0] for head in self.heads]
        combined = torch.cat(self.head_outputs, dim=-1)
        output = self.output_layer(combined)
        return output
