from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
p = 113
a = np.arange(p)
f = sum(np.cos(2 * np.pi * k * a / p) for k in (16, 18, 53))
F = np.fft.fft(f)

n_pos = int((np.abs(f) > 1e-9).sum())
n_freq = int((np.abs(F) > 1e-9).sum())
print(f"nonzero positions: {n_pos}, nonzero frequencies: {n_freq}, "
      f"sum: {n_pos + n_freq} (bound: >= {p + 1})")

fig, ax = plt.subplots(1, 2, figsize=(11, 3.5))
ax[0].plot(a, f, "o-", ms=3)
ax[0].set(title="position domain", xlabel="a")
ax[1].bar(range(p), np.abs(F))
ax[1].set(title="frequency domain", xlabel="frequency k")
plt.tight_layout()
out = ROOT / "results" / "figures" / "uncertainty_demo.png"
out.parent.mkdir(parents=True, exist_ok=True)
plt.savefig(out, dpi=150, bbox_inches="tight")
print("saved:", out)
plt.show()