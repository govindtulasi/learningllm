import torch
import torch.nn as nn
from maskedselfattention import MaskedSelfAttention

class MaskedMultiHeadAttention(nn.Module):

    def __init__(self, d_model, num_heads):
        super().__init__()

        assert d_model % num_heads == 0

        d_k = d_model // num_heads

        self.heads = nn.ModuleList([MaskedSelfAttention(d_model , d_k) for _ in range(num_heads)])

        self.OutputLayer = nn.Linear(d_model, d_model)

    def forward(self, x):

        head_outputs = [head(x) for head in self.heads]

        combined = torch.cat(head_outputs, dim=-1)

        output = self.OutputLayer(combined)

        return output


device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

X = torch.randn(2, 4, 8).to(device)

model = MaskedMultiHeadAttention(
    d_model=8,
    num_heads=2
).to(device)

output = model(X)

print("Input shape:", X.shape)
print("Output shape:", output.shape)
print("Device:", output.device)
print (output)