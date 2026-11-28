# %%
import sys, os
sys.path.insert(0, os.path.abspath(".."))
from src.data import make_dataset
from src.model import Config, Transformer

# %%
(xt, yt), _ = make_dataset()
model = Transformer(Config())
out = model(xt[:8])
print(out.shape)   # should be torch.Size([8, 113])
print(sum(p.numel() for p in model.parameters()), "parameters")
