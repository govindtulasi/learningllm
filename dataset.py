import torch
from torch.utils.data import Dataset
from collate import collate_fn
from torch.utils.data import DataLoader

class TranslationDataset(Dataset):

    def __init__(self, data):
        self.data = data

    def __len__(self):

        return len(self.data)

    def __getitem__(self, index):

        src, tgt_input, tgt_output = self.data[index]
        return (
            torch.tensor(src),
            torch.tensor(tgt_input),
            torch.tensor(tgt_output)
        )

data = [
    ([3, 4, 5], [1, 6, 7], [6, 7, 2]),
    ([3, 4], [1, 6], [6, 2]),
    ([5, 3, 4], [1, 7, 6], [7, 6, 2])
]

dataset = TranslationDataset(data)

dataloader = DataLoader(
    dataset,
    batch_size=2,
    shuffle=True,
    collate_fn=collate_fn
)


