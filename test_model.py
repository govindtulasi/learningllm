
import torch
from transformer import Transformer
from tokenizer import Tokenizer

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load tokenizer
tokenizer = Tokenizer()
tokenizer.load_vocab("vocabulary.json")

# Model parameters
vocab_size = len(tokenizer.word_to_id)
d_model = 64
num_heads = 4
d_ff = 256
num_layers = 2
max_len = 100

# Create model
model = Transformer(
    vocab_size,
    d_model,
    num_heads,
    d_ff,
    num_layers,
    max_len
).to(device)

# Load checkpoint
checkpoint = torch.load(
    "transformer_checkpoint.pth",
    map_location=device,
    weights_only=True
)

model.load_state_dict(checkpoint["model_state_dict"])

# Switch to evaluation mode
model.eval()

print("Checkpoint loaded successfully!")
print("Device:", device)
print("Epoch:", checkpoint["epoch"])
print("Loss:", checkpoint["loss"])
print("Vocabulary size:", vocab_size)
