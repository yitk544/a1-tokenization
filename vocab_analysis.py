import sys
from tokenizers import Tokenizer

DATA = "/srv/data/lt2326-h26/a1"
name = sys.argv[1]
bpe = Tokenizer.from_file(name + ".json")
vocab_size = bpe.get_vocab_size()
langs = ["en", "tr", "zh"]

# count how often each token appears in each language
counts = {}
for lang in langs:
    counts[lang] = [0] * vocab_size
    with open(f"{DATA}/train/{lang}.txt", encoding="utf-8") as f:
        for line in f:
            for i in bpe.encode(line.rstrip("\n")).ids:
                counts[lang][i] = counts[lang][i] + 1

# put each token into a group
groups = {"en": 0, "tr": 0, "zh": 0, "shared": 0, "unused": 0}
examples = {"en": [], "tr": [], "zh": [], "shared": []}
for i in range(vocab_size):
    total = counts["en"][i] + counts["tr"][i] + counts["zh"][i]
    if total == 0:
        groups["unused"] = groups["unused"] + 1
        continue

    best_lang = "en"
    for lang in langs:
        if counts[lang][i] > counts[best_lang][i]:
            best_lang = lang

    if counts[best_lang][i] / total >= 0.9:
        group = best_lang
    else:
        group = "shared"
    groups[group] = groups[group] + 1
    examples[group].append((total, bpe.decode([i])))

print(name, groups)

for group in examples:
    examples[group].sort(reverse=True)
    top = []
    for count, token in examples[group][:15]:
        top.append(token)
    print(group, top)