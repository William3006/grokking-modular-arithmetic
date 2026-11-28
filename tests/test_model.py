import torch
import torch.nn.functional as F
from src.model import Config, Attention

# %%
def test_attention_matches_pytorch():
    torch.manual_seed(0)
    cfg = Config()
    attn = Attention(cfg)
    x = torch.randn(4, cfg.seq_len, cfg.d_model)

    mine = attn(x)
    B, T, D = x.shape
    H, dh = cfg.n_heads, cfg.d_model // cfg.n_heads
    q, k, v = attn.qkv(x).split(D, dim=-1)
    q, k, v = (t.view(B, T, H, dh).transpose(1, 2) for t in (q, k, v))
    ref = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    ref = attn.out(ref.transpose(1, 2).reshape(B, T, D))

    assert torch.allclose(mine, ref, atol=1e-5)

# %%
def test_attention_is_causal():
    torch.manual_seed(0)
    cfg = Config()
    attn = Attention(cfg)
    x = torch.randn(2, cfg.seq_len, cfg.d_model)
    x2 = x.clone()
    x2[:, -1] += 1.0
    assert torch.allclose(attn(x)[:, :-1], attn(x2)[:, :-1], atol=1e-6)