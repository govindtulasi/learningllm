import csv
import json
from tokenizer import Tokenizer

tokenizer = Tokenizer()

tokenizer.load_vocab("vocabulary.json")

def prepare_data(csv_path, json_path):

    tokenized_data = []

    with open(csv_path, "r", encoding="utf-8") as file:
        reader = csv.DictReader(file)

        for row in reader:

            src = tokenizer.encode(row["source"])
            tgt = tokenizer.encode(row["target"])

            tgt_input = tgt[:-1]
            tgt_output = tgt[1:]

            tokenized_data.append({
                "src": src,
                "tgt_input": tgt_input,
                "tgt_output": tgt_output
            })

    with open(json_path, "w", encoding="utf-8") as file:
        json.dump(tokenized_data, file, ensure_ascii=False, indent=4)

    print(json_path, "saved successfully!")
    print("Examples:", len(tokenized_data))


prepare_data("train.csv", "tokenized_train.json")
prepare_data("validation.csv", "tokenized_validation.json")