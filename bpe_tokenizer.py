from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders

DATA = "/srv/data/lt2326-h26/a1"

files = []
for lang in ["en", "tr", "zh"]:
    files.append(f"{DATA}/train/{lang}.txt")

for size in [2000, 10000]:
    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()

    trainer = trainers.BpeTrainer(
        vocab_size=size,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tokenizer.train(files, trainer)

    tokenizer.save(f"bpe_{size}.json")
    print("saved bpe", size, "vocab size:", tokenizer.get_vocab_size())