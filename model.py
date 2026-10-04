import torch
import torch.nn as nn


class TransformerLM(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.token_emb = nn.Embedding(vocab_size, 256)
        self.pos_emb = nn.Embedding(256, 256)
        layer = nn.TransformerEncoderLayer(
            d_model=256,
            nhead=4,
            dim_feedforward=1024,
            dropout=0.1,
            batch_first=True,
            norm_first=True,
        )
        self.layers = nn.TransformerEncoder(layer, num_layers=2, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(256)
        self.output = nn.Linear(256, vocab_size)

    def forward(self, x):
        n = x.shape[1]
        h = self.token_emb(x) + self.pos_emb(torch.arange(n, device=x.device))
        mask = nn.Transformer.generate_square_subsequent_mask(n, device=x.device)
        h = self.layers(h, mask=mask, is_causal=True)
        h = self.norm(h)
        return self.output(h)


def count_params(module):
    total = 0
    for p in module.parameters():
        total = total + p.numel()
    return total


if __name__ == "__main__":
    for name, vocab_size in [("char", 9444), ("bpe_2000", 2001), ("bpe_10000", 10001)]:
        model = TransformerLM(vocab_size)
        print(name, vocab_size)
        print("  total:", count_params(model))
        print("  input embedding:", count_params(model.token_emb))
        print("  output layer:", count_params(model.output))