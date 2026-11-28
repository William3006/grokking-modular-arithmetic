import os
from src.model import Config
from src.train import TrainConfig, train

for seed in range(5):
    out = f"results/seed{seed}"
    if os.path.exists(f"{out}/ckpt_050000.pt"):
        continue
    train(Config(), TrainConfig(seed=seed, out_dir=out, log_every=200, ckpt_every=10000))