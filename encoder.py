import torch
import torch.nn as nn
from transformerencoder import TransformerEncoderLayer

class TransformerEncoder(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, num_layers):
        super().__init__()
        self.layers = nn.ModuleList([TransformerEncoderLayer(d_model, num_heads, d_ff) for _ in range(num_layers)])

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x

X = torch.randn(2,5,4)

model = TransformerEncoder(d_model=4, num_heads=2, d_ff=16, num_layers=6)

output = model(X)

print("Input shape:", X.shape)
print("Output shape:", output.shape)
print("Output:", output)