import json
import os
from dataclasses import dataclass, asdict

import torch
import torch.nn.functional as F

from src.data import make_dataset
from src.model import Config, Transformer

device = "cuda" if torch.cuda.is_available() else "cpu"


@dataclass
class TrainConfig:
    lr: float = 1e-3
    weight_decay: float = 1.0      
    betas: tuple = (0.9, 0.98)
    n_steps: int = 50000
    train_frac: float = 0.3
    seed: int = 0
    log_every: int = 200
    ckpt_every: int = 2000
    out_dir: str = "results/run1"


@torch.no_grad()
def evaluate(model, x, y):
    logits = model(x)
    loss = F.cross_entropy(logits.double(), y).item()
    acc = (logits.argmax(dim=-1) == y).float().mean().item()
    return loss, acc

    
def weight_norm(model):
    return torch.sqrt(sum((p ** 2).sum() for p in model.parameters())).item()


def train(model_cfg=None, tcfg=None):
    model_cfg = model_cfg or Config()
    tcfg = tcfg or TrainConfig()
    torch.manual_seed(tcfg.seed)
    print("device:", device)

    (xt, yt), (xv, yv) = make_dataset(model_cfg.p, tcfg.train_frac, tcfg.seed)
    xt, yt, xv, yv = (t.to(device) for t in (xt, yt, xv, yv))
    model = Transformer(model_cfg).to(device)
    opt = torch.optim.AdamW(
        model.parameters(), lr=tcfg.lr, betas=tcfg.betas, weight_decay=tcfg.weight_decay
    )

    os.makedirs(tcfg.out_dir, exist_ok=True)
    log = []

    def write_log():
        tmp = os.path.join(tcfg.out_dir, "log.json.tmp")
        with open(tmp, "w") as f:
            json.dump({"train_cfg": asdict(tcfg), "model_cfg": asdict(model_cfg),
                       "log": log}, f)
        os.replace(tmp, os.path.join(tcfg.out_dir, "log.json"))

        
    def record(step):
        tr_loss, tr_acc = evaluate(model, xt, yt)
        va_loss, va_acc = evaluate(model, xv, yv)
        log.append({
            "step": step,
            "train_loss": tr_loss, "train_acc": tr_acc,
            "val_loss": va_loss, "val_acc": va_acc,
            "weight_norm": weight_norm(model),
        })
        print(f"step {step:6d} | train {tr_loss:.4f} / {tr_acc:.3f} | "
              f"val {va_loss:.4f} / {va_acc:.3f}")
        write_log()

    def checkpoint(step):
        torch.save(
            {"model": model.state_dict(), "step": step, "model_cfg": asdict(model_cfg)},
            os.path.join(tcfg.out_dir, f"ckpt_{step:06d}.pt"),
        )
    for step in range(tcfg.n_steps):
        if step % tcfg.log_every == 0:
            record(step)
        if step % tcfg.ckpt_every == 0:
            checkpoint(step)

        loss = F.cross_entropy(model(xt).double(), yt) 
        opt.zero_grad()
        loss.backward()
        opt.step()

    record(tcfg.n_steps)
    checkpoint(tcfg.n_steps)
    return model, log




if __name__ == "__main__":
    train()