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

def sentence_bpc(sent):
    ids = [eos] + encode(sent) + [eos]
    ids = torch.tensor(ids)
    x = ids[:-1].unsqueeze(0).to(device)
    y = ids[1:].to(device)
    with torch.no_grad():
        logits = model(x)
        loss = F.cross_entropy(logits.reshape(-1, vocab_size), y, reduction="sum")
    return loss.item() / (len(sent) + 1) / math.log(2)

results = {}
for lang in ["en", "tr", "zh"]:
    with open(f"{DATA}/test/{lang}.txt", encoding="utf-8") as f:
        sentences = f.read().splitlines()
    results[lang] = []
    for sent in sentences:
        if len(sent) > 100:
            continue
        results[lang].append([sent, sentence_bpc(sent)])
    print(lang, len(results[lang]), "sentences")

with open(f"sent_bpc_{name}.json", "w", encoding="utf-8") as f:
    json.dump(results, f, ensure_ascii=False)