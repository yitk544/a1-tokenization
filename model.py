import torch
import torch.nn as nn

emb = nn.Embedding(2000, 256)

ids = torch.tensor([[5, 17, 300]])
vectors = emb(ids)

print(ids.shape)
print(vectors.shape)
print(vectors[0][0][:5])

pos_emb = nn.Embedding(256, 256)

positions = torch.arange(3)
pos_vectors = pos_emb(positions)

print(positions)
print(pos_vectors.shape)

h = vectors + pos_vectors
print(h.shape)

layer = nn.TransformerEncoderLayer(
    d_model=256,
    nhead=4,
    dim_feedforward=1024,
    dropout=0.1,
    batch_first=True,
    norm_first=True,
)
mask = nn.Transformer.generate_square_subsequent_mask(3)
print(mask)

out = layer(h, src_mask=mask, is_causal=True)
print(out.shape)