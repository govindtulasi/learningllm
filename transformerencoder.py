import torch
import torch.nn as nn
from multiheadattention import MultiHeadAttention

class TransformerEncoderLayer(nn.Module):
    def __init__(self, d_model,num_heads,d_ff):
        super().__init__()

        self.attention = MultiHeadAttention(d_model,num_heads)

        self.norm1 = nn.LayerNorm(d_model)

        self.ff = nn.Sequential(nn.Linear(d_model,d_ff),nn.ReLU(),nn.Linear(d_ff,d_model))
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self,x, src_padding_mask=None):
        attention_output = self.attention(x,src_padding_mask)
        x = self.norm1(x + attention_output)

        ff_n_output = self.ff(x)
        x = self.norm2(x + ff_n_output)
        return x
    