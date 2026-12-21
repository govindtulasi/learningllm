import torch
import torch.nn as nn
from positional_encoding import PositionalEncoding
from transformerdecoder import TransformerDecoder

class TransformerDecoderModel(nn.Module):
    def __init__(self, vocab_size, d_model, num_heads, d_ff, num_layers, max_len):
        super().__init__()

        self.embedding = nn.Embedding(vocab_size, d_model)

        self.positionalencoding = PositionalEncoding(d_model=d_model, max_len=max_len)

        self.decoder = TransformerDecoder(d_model=d_model,d_ff=d_ff,num_layers=num_layers,num_heads=num_heads)

        self.OutputLayer = nn.Linear(d_model, vocab_size)

    def forward(self, token_ids, encoder_x, src_padding_mask=None):

        tgt_padding_mask = (token_ids != 0)

        x = self.embedding(token_ids)

        x = self.positionalencoding(x)

        x = self.decoder(x, encoder_x, src_padding_mask= src_padding_mask, tgt_padding_mask=tgt_padding_mask)

        logits = self.OutputLayer(x)

        return logits

