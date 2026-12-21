import torch
import torch.nn as nn
from selfattention import SelfAttention
from maskedselfattention import MaskedSelfAttention
from transformer import Transformer

vocab_size = 1000
d_model = 64
num_heads = 4
d_ff = 256
num_layers = 2
max_len = 100

model = Transformer(vocab_size=vocab_size, d_model=d_model,num_heads=num_heads,d_ff=d_ff,num_layers=num_layers,max_len= max_len)

src = torch.tensor([
    [3, 4, 5, 0, 0],
    [3, 4, 0, 0, 0]
])

tgt = torch.tensor([
    [1, 6, 7],
    [1, 6, 0]
])

output = model(src, tgt)

print("Output shape:", output.shape)
print("All values finite:", torch.isfinite(output).all())