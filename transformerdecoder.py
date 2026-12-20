import torch
import torch.nn as nn
from decoder import DecoderTransformerLayer

class TransformerDecoder(nn.Module):
    def __init__ (self, d_model, d_ff, num_layers, num_heads):

        super().__init__()

        self.layers = nn.ModuleList([DecoderTransformerLayer(d_model=d_model, num_heads=num_heads, d_ff=d_ff) for _ in range(num_layers)])

    def forward(self,decoder_x, encoder_x):
        for layer in self.layers:
            decoder_x = layer(decoder_x=decoder_x, encoder_x=encoder_x)

        return decoder_x

    



        