import torch
from transformer import Transformer

model = Transformer(vocab_size=8, d_model=32, num_heads=4, d_ff=64, num_layers=2, max_len=20)
model.eval()

tgt   = torch.tensor([[1, 6, 7]])
src_a = torch.tensor([[3, 4, 5]])
src_b = torch.tensor([[3, 4, 5, 0, 0]])     # same sentence plus 2 pads

with torch.no_grad():
    print(torch.allclose(model(src_a, tgt), model(src_b, tgt), atol=1e-5))   # want True

tgt_a = torch.tensor([[1, 6, 7]])
tgt_b = torch.tensor([[1, 6, 7, 0, 0]])     # pads at the end of the target

with torch.no_grad():
    out_a = model(src_a, tgt_a)
    out_b = model(src_a, tgt_b)
    print(torch.allclose(out_a, out_b[:, :3], atol=1e-5))                    # want True