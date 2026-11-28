# %%
import torch
import torch.nn.functional as F
from src.data import make_dataset
from src.model import Config, Transformer

(xt, yt), _ = make_dataset()
x, y = xt[:10], yt[:10]

model = Transformer(Config())
opt = torch.optim.AdamW(model.parameters(), lr=1e-3)

for step in range(300):
    loss = F.cross_entropy(model(x), y)
    opt.zero_grad()
    loss.backward()
    opt.step()
    if step % 50 == 0:
        print(step, loss.item())