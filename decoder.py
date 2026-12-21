import torch
import torch.nn as nn
from masked_multi_head_attention import MaskedMultiHeadAttention
from multiheadcrossattention import MultiHeadCrossAttention

class DecoderTransformerLayer(nn.Module):
    def __init__(self, d_model, num_heads, d_ff):
        super().__init__()

        self.masked_attention = MaskedMultiHeadAttention(d_model=d_model, num_heads=num_heads)

        self.norm1 = nn.LayerNorm(d_model)

        self.multiheadcrossattention = MultiHeadCrossAttention(d_model, num_heads)

        self.norm2 = nn.LayerNorm(d_model)

        self.ffn = nn.Sequential(nn.Linear(d_model, d_ff),nn.ReLU(),nn.Linear(d_ff,d_model))        

        self.norm3 = nn.LayerNorm(d_model)

    def forward(self, encoder_x, decoder_x, src_padding_mask=None, tgt_padding_mask=None):

        attention_output = self.masked_attention(decoder_x, tgt_padding_mask)

        decoder_x = self.norm1( decoder_x+ attention_output)

        crossattention = self.multiheadcrossattention(encoder_x, decoder_x, src_padding_mask)

        decoder_x = self.norm2(decoder_x + crossattention)

        ffn_output = self.ffn(decoder_x)

        decoder_x = self.norm3(decoder_x + ffn_output)

        return decoder_x




