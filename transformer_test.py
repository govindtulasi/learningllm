import torch
import torch.nn as nn

from transformer import Transformer

vocab_size = 1000
d_model = 64
num_heads = 4
d_ff = 256
num_layers = 2
max_len = 100

model = Transformer(vocab_size=vocab_size, d_model=d_model,num_heads=num_heads,d_ff=d_ff,num_layers=num_layers,max_len= max_len)

src = torch.randint(0, vocab_size, (2, 5))
tgt = torch.randint(0, vocab_size, (2, 3))

output = model(src, tgt)

