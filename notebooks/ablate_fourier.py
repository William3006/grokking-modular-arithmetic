import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.analysis import ablate, key_freqs, load, pair_energy, run_data
from src.train import evaluate

run = sys.argv[1] if len(sys.argv) > 1 else "run1"
step = int(sys.argv[2]) if len(sys.argv) > 2 else 50000

model, cfg = load(run, step)
p = cfg.p
_, (xv, yv) = run_data(run, p)

print(f"{run} @ step {step} | baseline val acc: {evaluate(model, xv, yv)[1]:.3f}")
print(f"{'n':>2} {'freqs':<30} {'energy':>6} | {'keep acc / loss':>16} | {'remove acc / loss':>17}")
for n in range(1, 9):
    freqs = key_freqs(model, p, n)
    _, pairs = pair_energy(model, p)
    energy = pairs[[k - 1 for k in freqs]].sum().item()
    res = {m: evaluate(ablate(model, p, freqs, m), xv, yv) for m in ("keep", "remove")}
    print(f"{n:>2} {str(sorted(freqs)):<30} {energy:>6.2f} | "
          f"{res['keep'][1]:>7.3f} / {res['keep'][0]:>6.2f} | "
          f"{res['remove'][1]:>8.3f} / {res['remove'][0]:>6.2f}")