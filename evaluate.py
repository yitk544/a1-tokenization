import json
import sys
import math
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer
from model import TransformerLM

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

device = "cuda"

model = TransformerLM(vocab_size).to(device)
model.load_state_dict(torch.load(f"model_{name}.pt", map_location=device, weights_only=True))
model.eval()

print("loaded", f"model_{name}.pt", "vocab size:", vocab_size)