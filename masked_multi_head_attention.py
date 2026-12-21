import torch
import torch.nn as nn
from maskedselfattention import MaskedSelfAttention

class MaskedMultiHeadAttention(nn.Module):

    def __init__(self, d_model, num_heads):
        super().__init__()

        assert d_model % num_heads == 0

        d_k = d_model // num_heads

        self.heads = nn.ModuleList([MaskedSelfAttention(d_model , d_k) for _ in range(num_heads)])

        self.OutputLayer = nn.Linear(d_model, d_model)

    def forward(self, x, padding_masks = None):

        head_outputs = [head(x, padding_masks) for head in self.heads]

        combined = torch.cat(head_outputs, dim=-1)

        output = self.OutputLayer(combined)

        return output

