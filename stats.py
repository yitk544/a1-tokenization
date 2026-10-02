import json
from tokenizers import Tokenizer

with open("char_vocab.json", encoding="utf-8") as f:
    id_to_char = json.load(f)

char_to_id = {}
for i in range(len(id_to_char)):
    char_to_id[id_to_char[i]] = i


def char_encode(text):
    ids = []
    for ch in text:
        if ch in char_to_id:
            ids.append(char_to_id[ch])
        else:
            ids.append(char_to_id["<unk>"])
    return ids

bpe_small = Tokenizer.from_file("bpe_2000.json")
bpe_large = Tokenizer.from_file("bpe_10000.json")

print(len(id_to_char))

print(char_encode("猫叫"))
print(bpe_small.encode("猫叫").ids)
print(bpe_large.encode("猫叫").ids)