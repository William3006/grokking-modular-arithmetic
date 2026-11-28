import sys
from pathlib import Path

import matplotlib.pyplot as plt
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.analysis import ROOT, freq_component, key_freqs, load

run = sys.argv[1] if len(sys.argv) > 1 else "run1"
step = int(sys.argv[2]) if len(sys.argv) > 2 else 50000

model, cfg = load(run, step)
p = cfg.p
W = model.tok_emb.weight.detach()[:p]
freqs = sorted(key_freqs(model, p, 4))
a = torch.arange(p)

fig, ax = plt.subplots(2, len(freqs), figsize=(4 * len(freqs), 7.5))
for j, k in enumerate(freqs):
    Wk = freq_component(W, p, k)
    U, S, _ = torch.linalg.svd(Wk, full_matrices=False)
    c = (U[:, :2] * S[:2]).numpy()
    ax[0, j].scatter(c[:, 0], c[:, 1], c=a, cmap="viridis", s=18)
    ax[0, j].set(title=f"k = {k}: embeddings in 2D", aspect="equal")
    ax[1, j].plot(a, c[:, 0], "o-", ms=3)
    ax[1, j].set(title=f"k = {k}: first component vs a", xlabel="number a")

plt.tight_layout()
out = ROOT / "results" / "figures" / f"waves_{run}.png"
plt.savefig(out, dpi=150, bbox_inches="tight")
print("key frequencies:", freqs, "| saved:", out)
plt.show()