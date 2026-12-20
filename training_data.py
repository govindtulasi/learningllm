import torch

vocab = {
    "<PAD>": 0,
    "<BOS>": 1,
    "<EOS>": 2,
    "I": 3,
    "love": 4,
    "AI": 5,
    "J'aime": 6,
    "l'IA": 7
}

source = ["I", "love", "AI"]

target = ["J'aime", "l'IA"]

src_ids = [vocab[word] for word in source]


tgt_ids = [vocab["<BOS>"]]
tgt_ids += [vocab[word] for word in target]
tgt_ids += [vocab["<EOS>"]]

tgt_input = tgt_ids[:-1]
tgt_output = tgt_ids[1:]

src = torch.tensor([src_ids])
tgt_input = torch.tensor([tgt_input])
tgt_output = torch.tensor([tgt_output])