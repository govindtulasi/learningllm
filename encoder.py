import torch
import torch.nn as nn
from transformerencoder import TransformerEncoderLayer

class TransformerEncoder(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, num_layers):
        super().__init__()
        self.layers = nn.ModuleList([TransformerEncoderLayer(d_model, num_heads, d_ff) for _ in range(num_layers)])

    def forward(self, x, src_padding_mask= None):
        for layer in self.layers:
            x = layer(x,src_padding_mask)
        return x

