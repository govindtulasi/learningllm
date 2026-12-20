import torch
from torch.nn.utils.rnn import pad_sequence

PAD = 0

sequences = [
    torch.tensor([3, 4, 5]),
    torch.tensor([3, 4]),
    torch.tensor([5, 3, 4, 6])
]

padded = pad_sequence(
    sequences,
    batch_first=True,
    padding_value=PAD
)

src_mask = (padded != PAD)

