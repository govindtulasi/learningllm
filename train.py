
import torch
import torch.nn as nn

from transformer import Transformer
from tokenizer import Tokenizer
from dataset import train_dataloader, validation_dataloader
from save_checkpoint import save_checkpoint

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

tokenizer = Tokenizer()
tokenizer.load_vocab("vocabulary.json")

vocab_size = len(tokenizer.word_to_id)

d_model = 64
num_heads = 4
d_ff = 256
num_layers = 2
max_len = 100

model = Transformer( vocab_size, d_model, num_heads,d_ff,num_layers, max_len).to(device)


criterion = nn.CrossEntropyLoss(ignore_index=0)

optimizer = torch.optim.Adam(model.parameters(),lr=0.001)



epochs = 10

for epoch in range(epochs):

    model.train()
    total_train_loss = 0

    for src, tgt_input, tgt_output in train_dataloader:

        src = src.to(device)
        tgt_input = tgt_input.to(device)
        tgt_output = tgt_output.to(device)

        optimizer.zero_grad()

        output = model(src, tgt_input)

        loss = criterion(output.reshape(-1, vocab_size),tgt_output.reshape(-1) )

        assert torch.isfinite(loss), "Training loss became NaN or Inf"

        loss.backward()
        optimizer.step()

        total_train_loss += loss.item()

    average_train_loss = total_train_loss / len(train_dataloader)

    model.eval()
    total_validation_loss = 0

    with torch.no_grad():

        for src, tgt_input, tgt_output in validation_dataloader:

            src = src.to(device)
            tgt_input = tgt_input.to(device)
            tgt_output = tgt_output.to(device)

            output = model(src, tgt_input)

            loss = criterion(
                output.reshape(-1, vocab_size),
                tgt_output.reshape(-1)
            )

            total_validation_loss += loss.item()

    average_validation_loss = (total_validation_loss / len(validation_dataloader))

  
    save_checkpoint( model,optimizer,epoch + 1,average_validation_loss, "transformer_checkpoint.pth")

    print(
        f"Epoch {epoch + 1}/{epochs} | "
        f"Training Loss: {average_train_loss:.4f} | "
        f"Validation Loss: {average_validation_loss:.4f}"
    )
