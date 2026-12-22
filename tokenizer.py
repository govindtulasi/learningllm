import torch
import csv
import json
class Tokenizer():

    def __init__(self):

        self.word_to_id = {
                            "<PAD>" : 0,
                            "<UNK>" : 1,
                            "<BOS>" : 2,
                            "<EOS>" : 3
        }

        self.id_to_word = {
                            0 : "<PAD>",
                            1 : "<UNK>",
                            2 : "<BOS>",
                            3 : "<EOS>"
        }


    def build_vocabulary(self, text):

        words = text.lower().split()

        for word in words:

            if word not in self.word_to_id:
            

                index = len(self.word_to_id)
                self.word_to_id[word] = index
                self.id_to_word[index] = word

    def build_vocab_from_csv(self, file_path):

        all_text = []

        with open(file_path, "r", encoding="utf-8") as file:

            reader = csv.DictReader(file)
            for row in reader:
                all_text.append(row["source"])
                all_text.append(row["target"])

        combined_text = " ".join(all_text)

        self.build_vocabulary(combined_text)

    def save_vocab(self,file_path):
        vocab = {
            "word_to_id" : self.word_to_id,
            "id_to_word" : self.id_to_word
        }

        with open(file_path, "w", encoding="utf-8") as file:
            json.dump(vocab, file,ensure_ascii=False,indent=4)

        print("Vocab saved sucsessfully")

    def load_vocab(self,file_path):
        with open(file_path, "r", encoding="utf-8") as file:
            vocab = json.load(file)

        self.word_to_id = vocab["word_to_id"]
        self.id_to_word = {
                int(token_id): word
                for token_id , word in vocab["id_to_word"].items()
        }
        print("Vocabulary loaded successfully!")

    def encode(self,text):

        token_ids = []
        words = text.lower().split()
        token_ids.append(self.word_to_id["<BOS>"])

        for word in words:

            token_id = self.word_to_id.get(word, 1)

            token_ids.append(token_id)

        token_ids.append(self.word_to_id["<EOS>"])
        return token_ids

    def decode(self, token_ids):
        words = []
        for token_id in token_ids:

            word = self.id_to_word.get(token_id, "<UNK>")

            words.append(word)

        return " ".join(words)
if __name__ == "__main__":

    tokenizer = Tokenizer()

    tokenizer.build_vocab_from_csv("train.csv")

    tokenizer.save_vocab("vocabulary.json")

    new_tokenizer = Tokenizer()

    new_tokenizer.load_vocab("vocabulary.json")

    print("Vocabulary size:", len(new_tokenizer.word_to_id))

    encoded = new_tokenizer.encode("hello how are you")

    print("Encoded:", encoded)

    print("Decoded:", new_tokenizer.decode(encoded))