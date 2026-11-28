from pathlib import Path

import torch

import copy
import json

from src.data import make_dataset
from src.train import evaluate

from src.model import Config, Transformer

ROOT = Path(__file__).resolve().parents[1]


def load(run, step):
    path = ROOT / "results" / run / f"ckpt_{step:06d}.pt"
    ckpt = torch.load(path, map_location="cpu")
    cfg = Config(**ckpt["model_cfg"])
    model = Transformer(cfg)
    model.load_state_dict(ckpt["model"])
    return model.eval(), cfg


def embedding_spectrum(model, p):
    """Fraction of the embedding's energy at each Fourier frequency k (k = 0..p-1)."""
    W = model.tok_emb.weight.detach()[:p]      
    power = torch.fft.fft(W, dim=0).abs().pow(2).sum(dim=1)
    return power / power.sum()



def pair_energy(model, p):
    """Energy fraction at k = 0 (dc) and at each k = 1..p//2 (k and p-k merged).
    pairs[i] is frequency i+1, and dc + pairs.sum() == 1."""
    spec = embedding_spectrum(model, p)
    ks = torch.arange(1, p // 2 + 1)
    return spec[0], spec[ks] + spec[p - ks]


def key_freqs(model, p, n=5):
    _, pairs = pair_energy(model, p)
    return (pairs.topk(n).indices + 1).tolist()


def freq_component(W, p, k):
    """Part of W (shape [p, d]) living at frequency k and its mirror p-k."""
    F = torch.fft.fft(W, dim=0)
    sel = torch.zeros(p, dtype=torch.bool)
    sel[k] = sel[p - k] = True
    return torch.fft.ifft(F * sel[:, None], dim=0).real


def ablate(model, p, freqs, mode):
    """Copy of the model with its token embedding filtered in Fourier space.
    mode: 'keep' (only key freqs), 'keep+dc' (key freqs and the mean), 'remove' (all but key freqs)."""
    m = copy.deepcopy(model)
    W = m.tok_emb.weight.data
    F = torch.fft.fft(W[:p], dim=0)
    sel = torch.zeros(p, dtype=torch.bool)
    for k in freqs:
        sel[k] = sel[p - k] = True
    if mode == "keep+dc":
        sel[0] = True
    if mode == "remove":
        sel = ~sel
    W[:p] = torch.fft.ifft(F * sel[:, None], dim=0).real
    return m


def run_data(run, p):
    """Rebuild the exact train/val split a run used, from its log.json."""
    with open(ROOT / "results" / run / "log.json") as f:
        t = json.load(f)["train_cfg"]
    return make_dataset(p, t["train_frac"], t["seed"])