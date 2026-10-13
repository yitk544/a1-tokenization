import json
import sys
import torch
from tokenizers import Tokenizer
import random

DATA = "/srv/data/lt2326-h26/a1"

# which tokenizer to use: char, bpe_2000 or bpe_10000
name = sys.argv[1]

# load the tokenizer
if name == "char":
    with open("char_vocab.json", encoding="utf-8") as f:
        id_to_char = json.load(f)
    char_to_id = {}
    for i in range(len(id_to_char)):
        char_to_id[id_to_char[i]] = i
    vocab_size = len(id_to_char)
else:
    bpe = Tokenizer.from_file(name + ".json")
    vocab_size = bpe.get_vocab_size()


def encode(text):
    if name == "char":
        ids = []
        for ch in text:
            ids.append(char_to_id.get(ch, 0))
        return ids
    else:
        return bpe.encode(text).ids


# one extra id that marks the end of a sentence
eos = vocab_size
vocab_size = vocab_size + 1

def load(split):
    ids = []
    for lang in ["en", "tr", "zh"]:
        with open(f"{DATA}/{split}/{lang}.txt", encoding="utf-8") as f:
            for line in f:
                ids.extend(encode(line.rstrip("\n")))
                ids.append(eos)
    return torch.tensor(ids)


train_ids = load("train")
valid_ids = load("valid")
print("tokenizer:", name, "vocab size:", vocab_size)
print("train tokens:", len(train_ids))
print("valid tokens:", len(valid_ids))

context_len = 256
batch_size = 32


def get_batch(data):
    x_list = []
    y_list = []
    for b in range(batch_size):
        start = random.randint(0, len(data) - context_len - 1)
        x_list.append(data[start : start + context_len])
        y_list.append(data[start + 1 : start + context_len + 1])
    return torch.stack(x_list), torch.stack(y_list)


x, y = get_batch(train_ids)
print("x shape:", x.shape)
print("y shape:", y.shape)
print("x first 8:", x[0][:8])
print("y first 8:", y[0][:8])