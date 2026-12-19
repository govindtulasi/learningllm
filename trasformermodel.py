import torch
import torch.nn as nn

from positional_encoding import PositionalEncoding
from encoder import TransformerEncoder

class TransformerModel(nn.Module):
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

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

model = TransformerModel(
    vocab_size=1000,
    d_model=64,
    num_heads=4,
    d_ff=256,
    num_layers=6,
    max_len=100
).to(device)

token_ids = torch.tensor([
    [12, 45, 8, 91, 23],
    [34, 56, 78, 12, 90]
]).to(device)

output = model(token_ids)

print("Device:", output.device)
print("Input shape:", token_ids.shape)
print("Output shape:", output.shape)
print("Embedding shape:", model.embedding(token_ids).shape)    

