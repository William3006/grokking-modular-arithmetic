import sys
from pathlib import Path

import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.analysis import ROOT, embedding_spectrum, load

run = sys.argv[1] if len(sys.argv) > 1 else "run1"
steps = [2000, 8000, 12000, 50000]

fig, ax = plt.subplots(1, len(steps), figsize=(4 * len(steps), 3.5), sharey=True)
for a, step in zip(ax, steps):
    model, cfg = load(run, step)
    spec = embedding_spectrum(model, cfg.p)
    half = cfg.p // 2 + 1 
    a.bar(range(half), spec[:half].numpy())
    top = spec[:half].topk(5)
    a.set(title=f"step {step}", xlabel="frequency k")
    print(f"step {step}: top freqs {top.indices.tolist()}, "
          f"top-5 energy {top.values.sum():.2f}")
ax[0].set_ylabel("fraction of energy")

plt.tight_layout()
out = ROOT / "results" / "figures" / f"fourier_{run}.png"
plt.savefig(out, dpi=150, bbox_inches="tight")
print("saved:", out)
plt.show()