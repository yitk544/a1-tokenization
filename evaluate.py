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

context_len = 256


def eval_language(lang):
    with open(f"{DATA}/test/{lang}.txt", encoding="utf-8") as f:
        sentences = f.read().splitlines()

    ids = []
    n_chars = 0
    for sent in sentences:
        ids.extend(encode(sent))
        ids.append(eos)
        n_chars = n_chars + len(sent) + 1
    ids = torch.tensor(ids)

    total_loss = 0.0
    with torch.no_grad():
        for start in range(0, len(ids) - 1, context_len):
            end = min(start + context_len, len(ids) - 1)
            x = ids[start:end].unsqueeze(0).to(device)
            y = ids[start + 1 : end + 1].to(device)
            logits = model(x)
            loss = F.cross_entropy(logits.reshape(-1, vocab_size), y, reduction="sum")
            total_loss = total_loss + loss.item()
    return total_loss, n_chars


all_loss = 0.0
all_chars = 0
for lang in ["en", "tr", "zh"]:
    total_loss, n_chars = eval_language(lang)
    bpc = total_loss / n_chars / math.log(2)
    print(name, lang, "BPC:", round(bpc, 3))
    all_loss = all_loss + total_loss
    all_chars = all_chars + n_chars

overall = all_loss / all_chars / math.log(2)
print(name, "overall", "BPC:", round(overall, 3))