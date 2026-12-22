import torch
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
tokenizer = Tokenizer()

training_text = """
hello how are you
hello how are we
"""

tokenizer.build_vocabulary(training_text)

encoded = tokenizer.encode("hello how are you")

decoded = tokenizer.decode(encoded)

print("Vocabulary:", tokenizer.word_to_id)
print("Encoded:", encoded)
print("Decoded:", decoded)