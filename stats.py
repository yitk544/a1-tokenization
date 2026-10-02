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

def count_tokens(name, text):
    if name == "char":
        return len(char_encode(text))
    elif name == "bpe_2000":
        return len(bpe_small.encode(text).ids)
    else:
        return len(bpe_large.encode(text).ids)

vocab_sizes = {"char": len(id_to_char), "bpe_2000": 2000, "bpe_10000": 10000}

print("tokenizer  lang  vocab  tokens  tok/sent  char/tok")
for name in ["char", "bpe_2000", "bpe_10000"]:
    for lang in ["en", "tr", "zh"]:
        with open(f"/srv/data/lt2326-h26/a1/valid/{lang}.txt", encoding="utf-8") as f:
            sentences = f.read().splitlines()

        n_tokens = 0
        n_chars = 0
        for sent in sentences:
            n_tokens = n_tokens + count_tokens(name, sent)
            n_chars = n_chars + len(sent)

        tok_per_sent = n_tokens / len(sentences)
        char_per_tok = n_chars / n_tokens
        print(name, lang, vocab_sizes[name], n_tokens, round(tok_per_sent, 1), round(char_per_tok, 2))


def bpe_pieces(tokenizer, text):
    pieces = []
    for i in tokenizer.encode(text).ids:
        pieces.append(tokenizer.decode([i]))
    return pieces


examples = {
    "en": "He wrote many books about political scandals in France.",
    "tr": "İvan çar ilan edildikten sonra, Anastasia ilk Rus Çariçesi oldu.",
    "zh": "贴上邮票意味着为运送邮件缴纳了事先规定好的邮资。",
}

for lang in ["en", "tr", "zh"]:
    text = examples[lang]
    print()
    print(lang, text)
    print("char:", list(text))
    print("bpe_2000:", bpe_pieces(bpe_small, text))
    print("bpe_10000:", bpe_pieces(bpe_large, text))