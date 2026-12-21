import torch
import torch.nn as nn
from transformer import Transformer

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)


vocab_size = 1000
d_model = 64
num_heads = 4
d_ff = 256
num_layers = 2
max_len = 100

model = Transformer(vocab_size,d_model,num_heads,d_ff,num_layers,max_len).to(device)

criterion = nn.CrossEntropyLoss(ignore_index=0)

optimizer = torch.optim.SGD(model.parameters(),lr= 0.1)

src = torch.tensor([
    [3, 4, 5],
    [3, 4, 0]
]).to(device)

tgt_input = torch.tensor([
    [1, 6, 7],
    [1, 6, 0]
]).to(device)

tgt_output = torch.tensor([
    [6, 7, 2],
    [6, 2, 0]
]).to(device)

model.train()


for epoch in range(10):

    optimizer.zero_grad()

    output = model(src, tgt_input)

    loss = criterion(output.reshape(-1,vocab_size),tgt_output.reshape(-1))

    assert torch.isfinite(loss), "Loss became NaN or Inf"

    loss.backward()

    optimizer.step()

    print(f"Epoch {epoch+1}, Loss: {loss.item():.4f}")