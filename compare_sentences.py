import sys
import json
from tokenizers import Tokenizer

bpe = Tokenizer.from_file("bpe_2000.json")

lang = sys.argv[1]

# load the sentence scores of all three models
scores = {}
for name in ["char", "bpe_2000", "bpe_10000"]:
    with open(f"sent_bpc_{name}.json", encoding="utf-8") as f:
        scores[name] = json.load(f)[lang]

rows = []
for i in range(len(scores["char"])):
    sent = scores["char"][i][0]
    char_bpc = scores["char"][i][1]
    small_bpc = scores["bpe_2000"][i][1]
    big_bpc = scores["bpe_10000"][i][1]
    rows.append((small_bpc - char_bpc, sent, char_bpc, small_bpc, big_bpc))

# biggest difference first
rows.sort(reverse=True)
for diff, sent, c, s, b in rows[:5] + rows[-5:]:
    print(sent)
    print("  char", round(c, 2), "bpe_2000", round(s, 2), "bpe_10000", round(b, 2))

    pieces = []
    for i in bpe.encode(sent).ids:
        pieces.append(bpe.decode([i]))
    print("  bpe_2000 tokens:", len(pieces), pieces)