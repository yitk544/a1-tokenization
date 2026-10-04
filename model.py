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