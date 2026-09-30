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