import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.analysis import key_freqs, load

run = sys.argv[1] if len(sys.argv) > 1 else "run1"
model, cfg = load(run, 50000)
p = cfg.p

U = model.unembed.weight.detach()
power = torch.fft.fft(U, dim=0).abs().pow(2).sum(dim=1)
power = power / power.sum()
ks = torch.arange(1, p // 2 + 1)
pairs = power[ks] + power[p - ks]

print("unembed top freqs:", sorted((pairs.topk(5).indices + 1).tolist()))
print("embed   top freqs:", sorted(key_freqs(model, p, 5)))
print(f"unembed top-5 energy: {pairs.topk(5).values.sum():.2f}")