import json
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

name = sys.argv[1]

with open(f"losses_{name}.json") as f:
    results = json.load(f)

plt.plot(results["steps"], results["train_loss"], label="train")
plt.plot(results["steps"], results["valid_loss"], label="valid")
plt.xlabel("step")
plt.ylabel("loss")
plt.title(f"Learning curve ({name})")
plt.legend()
plt.savefig(f"loss_{name}.png")
print("saved", f"loss_{name}.png")