import json
import sys
import random
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer
from model import TransformerLM

DATA = "/srv/data/lt2326-h26/a1"

# which tokenizer to use: char, bpe_2000 or bpe_10000
name = sys.argv[1]
steps_total = int(sys.argv[2])
torch.manual_seed(0)
random.seed(0)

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


device = "cuda"

model = TransformerLM(vocab_size).to(device)

def valid_loss():
    model.eval()
    losses = []
    with torch.no_grad():
        for i in range(20):
            x, y = get_batch(valid_ids)
            x = x.to(device)
            y = y.to(device)
            logits = model(x)
            loss = F.cross_entropy(logits.reshape(-1, vocab_size), y.reshape(-1))
            losses.append(loss.item())
    model.train()
    return sum(losses) / len(losses)

optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
steps = []
train_losses = []
valid_losses = []

for step in range(steps_total + 1):
    x, y = get_batch(train_ids)
    x = x.to(device)
    y = y.to(device)

    logits = model(x)
    loss = F.cross_entropy(logits.reshape(-1, vocab_size), y.reshape(-1))

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if step % 100 == 0:
        v = valid_loss()
        steps.append(step)
        train_losses.append(loss.item())
        valid_losses.append(v)
        print("step", step, "train loss", round(loss.item(), 3), "valid loss", round(v, 3))

results = {
    "tokenizer": name,
    "steps": steps,
    "train_loss": train_losses,
    "valid_loss": valid_losses,
}
with open(f"losses_{name}.json", "w") as f:
    json.dump(results, f)
print("saved", f"losses_{name}.json")

torch.save(model.state_dict(), f"model_{name}.pt")
print("saved", f"model_{name}.pt")

