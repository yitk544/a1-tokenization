import json
DATA = "/srv/data/lt2326-h26/a1"

chars = set()
for lang in ["en", "tr", "zh"]:
    with open(f"{DATA}/train/{lang}.txt", encoding="utf-8") as f:
        for line in f:
            chars.update(line.rstrip("\n"))

print("number of distinct characters:", len(chars))

for lang in ["en", "tr", "zh"]:
    with open(f"{DATA}/train/{lang}.txt", encoding="utf-8") as f:
        lang_chars = set(f.read().replace("\n", ""))
    print(lang, len(lang_chars))

id_to_char = ["<unk>"]
for ch in sorted(chars):
    id_to_char.append(ch)

char_to_id = {}
for i in range(len(id_to_char)):
    char_to_id[id_to_char[i]] = i

print("id_to_char size:", len(id_to_char))
print(id_to_char[:10])
print(char_to_id["<unk>"], char_to_id["a"])

def encode(text):
    ids = []
    for ch in text:
        if ch in char_to_id:
            ids.append(char_to_id[ch])
        else:
            ids.append(char_to_id["<unk>"])
    return ids

def decode(ids):
    text = ""
    for i in ids:
        text = text + id_to_char[i]
    return text


example = "Merhaba dünya! 你好世界"
ids = encode(example)
print(ids)
print(decode(ids))

with open("char_vocab.json", "w", encoding="utf-8") as f:
    json.dump(id_to_char, f, ensure_ascii=False)
print("saved char_vocab.json")