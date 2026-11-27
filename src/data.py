import csv
import torch
import sys, os
sys.path.insert(0, os.path.abspath(".."))  

# %%
def validate(train, val, p=113):
    """Raise ValueError if the dataset is wrong."""
    (xt, yt), (xv, yv) = train, val
    if len(xt) + len(xv) != p * p:
        raise ValueError("train + val size != p^2")
    tr = {tuple(r[:2]) for r in xt.tolist()}
    va = {tuple(r[:2]) for r in xv.tolist()}
    if tr & va:
        raise ValueError("train/val overlap")
    if len(tr | va) != p * p:
        raise ValueError("some (a, b) pairs are missing")
    for x, y in ((xt, yt), (xv, yv)):
        if not ((x[:, 0] + x[:, 1]) % p == y).all():
            raise ValueError("wrong labels")
        if not (x[:, 2] == p).all():
            raise ValueError("bad '=' token")

# %%
def generate_pairs(p=113):
    """Every (a, b, c) with c = (a + b) mod p."""
    return [(a, b, (a + b) % p) for a in range(p) for b in range(p)]

# %%
def save_csv(rows, path):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["a", "b", "c"])
        w.writerows(rows)

# %%
def load_csv(path):
    with open(path, newline="") as f:
        r = csv.reader(f)
        next(r)  # skip header
        return [tuple(map(int, row)) for row in r]

# %%
def split(rows, train_frac=0.3, seed=0):
    """Seeded shuffle, then cut. No overlap, nothing lost."""
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(rows), generator=g).tolist()
    n_train = int(len(rows) * train_frac)
    train = [rows[i] for i in perm[:n_train]]
    val = [rows[i] for i in perm[n_train:]]
    return train, val

# %%
def to_tensors(rows, p=113):
    a, b, c = (torch.tensor(col) for col in zip(*rows))
    eq = torch.full_like(a, p)           # "=" token has id p
    x = torch.stack([a, b, eq], dim=1)   # [N, 3]
    return x, c                          # c is the label, [N]

# %%
def make_dataset(p=113, train_frac=0.3, seed=0, check=True):
    train, val = split(generate_pairs(p), train_frac, seed)
    out = to_tensors(train, p), to_tensors(val, p)
    if check:
        validate(*out, p)
    return out
