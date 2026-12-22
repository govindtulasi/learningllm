
import json
import torch
from torch.utils.data import Dataset, DataLoader
from collate import collate_fn


class TranslationDataset(Dataset):

    def __init__(self, file_path):
        with open(file_path, "r", encoding="utf-8") as file:
            self.data = json.load(file)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        item = self.data[index]

        return (
            torch.tensor(item["src"], dtype=torch.long),
            torch.tensor(item["tgt_input"], dtype=torch.long),
             torch.tensor(item["tgt_output"], dtype=torch.long)
        )
    
train_dataset = TranslationDataset("tokenized_train.json")
validation_dataset = TranslationDataset("tokenized_validation.json")


# Create DataLoaders
train_dataloader = DataLoader(
    train_dataset,
    batch_size=8,
    shuffle=True,
    collate_fn=collate_fn
)

validation_dataloader = DataLoader(
    validation_dataset,
    batch_size=8,
    shuffle=False,
    collate_fn=collate_fn
)


if __name__ == "__main__":
    print("Training dataset size:", len(train_dataset))
    print("Validation dataset size:", len(validation_dataset))

    for src, tgt_input, tgt_output in train_dataloader:
        print("Source:", src)
        print("Target input:", tgt_input)
        print("Target output:", tgt_output)
        break
