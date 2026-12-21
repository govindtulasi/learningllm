import torch
import torch.nn as nn
from crossattention import CrossAttention
class MultiHeadCrossAttention(nn.Module):
    def __init__(self, d_model, num_heads):
        super().__init__()
        assert d_model % num_heads == 0

        d_k =   d_model // num_heads

        self.heads = nn.ModuleList([CrossAttention(d_model=d_model, d_k= d_k) for _ in range(num_heads)])

        self.OutputLayer = nn.Linear(d_model ,d_model)

    def forward (self,encoder_x,decoder_x, src_padding_mask = None):

        head_output = [head(encoder_x, decoder_x, src_padding_mask) for head in self.heads]

        combined = torch.cat(head_output, dim=-1)

        output = self.OutputLayer(combined)

        return output

