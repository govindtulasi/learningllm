import torch
from transformer import Transformer
from tokenizer import Tokenizer

def generate(model, src, max_len, BOS_id=2, Eos_id=3):

    model.eval()

    device = next(model.parameters()).device

    src = src.to(device)

    with torch.no_grad():

        src_padding_mask = (src != 0)

        enocder_x = model.encoder(src, src_padding_mask=src_padding_mask)

        generated = torch.tensor([[BOS_id]], dtype=torch.long, device=device)

        for _ in range(max_len):

            logits = model.decoder(generated, enocder_x, src_padding_mask=src_padding_mask)


            next_token_logits = logits[:, -1, :]
            next_token_logits[:, 0] = float("-inf")  # PAD
            next_token_logits[:, 1] = float("-inf")  # UNK
            next_token_logits[:, 2] = float("-inf")  # BOS

            next_token = torch.argmax(next_token_logits, dim= -1).unsqueeze(1)

            generated = torch.cat((generated, next_token) ,dim=1)

            if next_token.item() == Eos_id:
                break

        return generated

if __name__ == "__main__":

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    # Load tokenizer
    tokenizer = Tokenizer()
    tokenizer.load_vocab("vocabulary.json")

    vocab_size = len(tokenizer.word_to_id)

    # Model parameters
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
    model.eval()

    print("Model loaded successfully!")

    # English input
    english_sentence = input("English sentence: ")

    src_ids = tokenizer.encode(english_sentence)

    src = torch.tensor(
        [src_ids],
        dtype=torch.long,
        device=device
    )

    result = generate(model, src, max_len=10)

    print("English:", english_sentence)
    print("Generated token IDs:", result.tolist())
    print("French:", tokenizer.decode(result[0].tolist()))
   