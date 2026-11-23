# LT2326 Assignment 1: Multilingual Tokenization and Language Modeling

This repo trains three tokenizers (character level, BPE 2000, BPE 10000) on English, Turkish and Chinese,
then trains one small Transformer language model for each tokenizer and compares them with bits per character (BPC).

All scripts are run on mltgpu from this folder. The data is read from `/srv/data/lt2326-h26/a1`.

Tested with Python 3, torch 2.4.1 (CUDA), tokenizers 0.19.1 and matplotlib 3.9.2.

## 1. Train the tokenizers

```bash
python3 char_tokenizer.py
python3 bpe_tokenizer.py
```

- `char_tokenizer.py` makes `char_vocab.json` (all characters in train, plus `<unk>`).
- `bpe_tokenizer.py` makes `bpe_2000.json` and `bpe_10000.json` (byte-level BPE, trained on the train files).

Token statistics on the validation data (characters per token, example sentences):

```bash
python3 stats.py
```

## 2. Train the models

The model is in `model.py` (2 layers, 4 heads, d_model 256, context 256).
`python3 model.py` prints the parameter counts.

Each model is trained for 5000 steps (batch 32 x 256 tokens, AdamW, lr 1e-3, seed 0):

```bash
CUDA_VISIBLE_DEVICES=1 nohup python3 -u train.py char 5000 > log_char.txt &
CUDA_VISIBLE_DEVICES=2 nohup python3 -u train.py bpe_2000 5000 > log_bpe_2000.txt &
CUDA_VISIBLE_DEVICES=3 nohup python3 -u train.py bpe_10000 5000 > log_bpe_10000.txt &
```

This saves `model_<name>.pt` and `losses_<name>.json`. To plot the training curves (`loss_<name>.png`):

```bash
python3 plot.py char
python3 plot.py bpe_2000
python3 plot.py bpe_10000
```

The three trained models are included in this repo, so you can skip training and go straight to evaluation.

## 3. Evaluate

Test BPC for each language and overall:

```bash
CUDA_VISIBLE_DEVICES=1 python3 evaluate.py char
CUDA_VISIBLE_DEVICES=1 python3 evaluate.py bpe_2000
CUDA_VISIBLE_DEVICES=1 python3 evaluate.py bpe_10000
```

## 4. Analysis

Who gets the vocabulary (a token belongs to a language if at least 90% of its uses in train are in that language, otherwise it is shared):

```bash
python3 vocab_analysis.py bpe_2000
python3 vocab_analysis.py bpe_10000
```

Error analysis. First score every test sentence (up to 100 characters) with each model, which saves `sent_bpc_<name>.json`:

```bash
CUDA_VISIBLE_DEVICES=1 python3 error_analysis.py char
CUDA_VISIBLE_DEVICES=1 python3 error_analysis.py bpe_2000
CUDA_VISIBLE_DEVICES=1 python3 error_analysis.py bpe_10000
```

Then show the Chinese sentences where bpe_2000 is much worse or much better than char, with their bpe_2000 tokens:

```bash
python3 compare_sentences.py zh
```

The output used in the report is saved in `error_examples_zh.txt`.

## Files

| File | What it does |
|---|---|
| `char_tokenizer.py`, `bpe_tokenizer.py` | train the tokenizers |
| `stats.py` | token statistics |
| `model.py` | the Transformer language model |
| `train.py`, `plot.py` | training and loss curves |
| `evaluate.py` | test BPC |
| `vocab_analysis.py` | vocabulary allocation |
| `error_analysis.py`, `compare_sentences.py` | error analysis |
| `play_loss.py` | small practice script for cross-entropy (not part of the experiment) |
