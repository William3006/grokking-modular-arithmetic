import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1] 
run = "seed0"
log_path = ROOT / "results" / run / "log.json"
print("reading:", log_path, "| exists:", log_path.exists())

d = json.load(open(log_path))["log"]
s = [r["step"] for r in d]

fig, ax = plt.subplots(1, 3, figsize=(16, 4))
ax[0].plot(s, [r["train_acc"] for r in d], label="train")
ax[0].plot(s, [r["val_acc"] for r in d], label="val")
ax[0].set(xlabel="step", ylabel="accuracy", title="Accuracy"); ax[0].legend()

ax[1].plot(s, [r["train_loss"] for r in d], label="train")
ax[1].plot(s, [r["val_loss"] for r in d], label="val")
ax[1].set(xlabel="step", ylabel="loss", yscale="log", title="Loss"); ax[1].legend()

ax[2].plot(s, [r["weight_norm"] for r in d])
ax[2].set(xlabel="step", ylabel="L2 norm", title="Weight norm")

plt.tight_layout()
out = ROOT / "results" / "figures" / f"grokking_{run}.png"
out.parent.mkdir(parents=True, exist_ok=True)
plt.savefig(out, dpi=150, bbox_inches="tight")
print("saved:", out)
plt.show()