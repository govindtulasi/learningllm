import torch
import torch.nn as nn
from transformer import Transformer

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

vocab_size = 1000
d_model = 64
num_heads = 4
d_ff = 256
num_layers = 2
max_len = 100

model = Transformer(
    vocab_size,
    d_model,
    num_heads,
    d_ff,
    num_layers,
    max_len
).to(device)

optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

criterion = nn.CrossEntropyLoss(ignore_index=0)

checkpoint = torch.load(
    "transformer_checkpoint.pth",
    map_location=device,
    weights_only=True
)

model.load_state_dict(checkpoint["model_state_dict"])
optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
start_epoch = checkpoint["epoch"]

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

for epoch in range(start_epoch, start_epoch + 10):
    optimizer.zero_grad()

    output = model(src, tgt_input)

    loss = criterion(
        output.reshape(-1, vocab_size),
        tgt_output.reshape(-1)
    )

    loss.backward()
    optimizer.step()

    print(f"Epoch {epoch + 1}, Loss: {loss.item():.4f}")

torch.save({
    "epoch": epoch + 1,
    "model_state_dict": model.state_dict(),
    "optimizer_state_dict": optimizer.state_dict(),
    "loss": loss.item()
})

print("Checkpoint loaded successfully!")
print("Epoch:", checkpoint["epoch"])
print("Loss:", checkpoint["loss"])