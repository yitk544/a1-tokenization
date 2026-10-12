import torch
import torch.nn.functional as F

# pretend the vocabulary has only 3 tokens: 0 = cat, 1 = chase, 2 = dog
# scores (logits) that the model gives at one position
logits = torch.tensor([[2.0, 0.5, 0.1]])

probs = torch.softmax(logits, dim=-1)
print("probabilities:", probs)

answer = torch.tensor([0])
print("correct answer is cat, loss:", F.cross_entropy(logits, answer))

answer = torch.tensor([2])
print("correct answer is dog, loss:", F.cross_entropy(logits, answer))