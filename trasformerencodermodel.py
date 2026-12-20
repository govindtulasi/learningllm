import torch
import torch.nn as nn

from positional_encoding import PositionalEncoding
from encoder import TransformerEncoder

class TransformerEncoderModel(nn.Module):
    def __init__(self, vocab_size, d_model, num_heads, d_ff, num_layers, max_len):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)

        self.pos_encoding = PositionalEncoding(d_model, max_len)
        self.enocder = TransformerEncoder(d_model, num_heads, d_ff, num_layers)

    def forward(self, token_embeddings):

        x = self.embedding(token_embeddings)

        x = self.pos_encoding(x)

        x = self.enocder(x)

        return x

