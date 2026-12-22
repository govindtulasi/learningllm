
import csv
import random

random.seed(42)
with open("dataset.csv", "r", encoding="utf-8") as file:
    reader = csv.DictReader(file)
    data = list(reader)

random.shuffle(data)

split_index = int(len(data) * 0.8)

train_data = data[:split_index]
validation_data = data[split_index:]


with open("train.csv", "w", encoding="utf-8", newline="") as file:
    writer = csv.DictWriter(
        file,
        fieldnames=["source", "target"]
    )
    writer.writeheader()
    writer.writerows(train_data)

with open("validation.csv", "w", encoding="utf-8", newline="") as file:
    writer = csv.DictWriter(
        file,
        fieldnames=["source", "target"]
    )
    writer.writeheader()
    writer.writerows(validation_data)

print("Dataset split successfully!")
print("Training examples:", len(train_data))
print("Validation examples:", len(validation_data))
