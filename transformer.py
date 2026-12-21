import torch
import torch.nn as nn
from trasformerencodermodel import TransformerEncoderModel
from transformerdecodermodel import TransformerDecoderModel

class Transformer(nn.Module):

    def __init__(self, vocab_size, d_model, num_heads, d_ff, num_layers, max_len):

        super().__init__()

        self.encoder = TransformerEncoderModel(vocab_size, d_model, num_heads, d_ff,num_layers, max_len)


        self.decoder = TransformerDecoderModel(vocab_size, d_model, num_heads, d_ff, num_layers, max_len)


    def forward(self,src,tgt):

        src_padding_masks = (src != 0)
        tgt_padding_masks = (tgt != 0)

        encoder_x = self.encoder(src, src_padding_mask= src_padding_masks)

        output = self.decoder(tgt, encoder_x, src_padding_mask= src_padding_masks)

        return output


