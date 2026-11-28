import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
fig, ax = plt.subplots(figsize=(7, 4))
jumps = []
for path in sorted((ROOT / "results").glob("seed*/log.json")):
    d = json.load(open(path))["log"]
    s = [r["step"] for r in d]
    v = [r["val_acc"] for r in d]
    ax.plot(s, v, alpha=0.7, label=path.parent.name)
    hit = next((st for st, a in zip(s, v) if a >= 0.95), None)
    print(path.parent.name, "first step with val acc >= 0.95:", hit)
    if hit is not None:
        jumps.append(hit)

if jumps:
    print(f"grokked in {len(jumps)} runs: mean {np.mean(jumps):.0f}, std {np.std(jumps):.0f}")
ax.set(xlabel="step", ylabel="val accuracy", title="Grokking across seeds")
ax.legend()
out = ROOT / "results" / "figures" / "seeds.png"
plt.savefig(out, dpi=150, bbox_inches="tight")
print("saved:", out)