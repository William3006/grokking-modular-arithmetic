import sys
from pathlib import Path

import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.analysis import ROOT, key_freqs, load, pair_energy

runs = sorted(c.parent.name for c in (ROOT / "results").glob("seed*/ckpt_050000.pt"))
if not runs:
    sys.exit("no finished seed runs yet")

fig, ax = plt.subplots(1, len(runs), figsize=(3.5 * len(runs), 3), sharey=True, squeeze=False)
for a, r in zip(ax[0], runs):
    model, cfg = load(r, 50000)
    _, pairs = pair_energy(model, cfg.p)
    a.bar(range(1, len(pairs) + 1), pairs.numpy())
    a.set(title=r, xlabel="frequency k")
    top = pairs.topk(5)
    print(f"{r}: key freqs {sorted(key_freqs(model, cfg.p, 5))}, top-5 energy {top.values.sum():.2f}")
ax[0][0].set_ylabel("fraction of energy")

plt.tight_layout()
out = ROOT / "results" / "figures" / "fourier_seeds.png"
plt.savefig(out, dpi=150, bbox_inches="tight")
print("saved:", out)
plt.show()