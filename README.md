# Grokking on Modular Addition

A from-scratch implementation of a small decoder-only transformer (no `nn.Transformer`, no Hugging Face), trained on `(a + b) mod 113` to reproduce **grokking**: the model memorizes the training set almost immediately, then much later suddenly generalizes to unseen pairs.

Based on Power et al. 2022 (*Grokking: Generalization Beyond Overfitting on Small Algorithmic Datasets*) and Nanda et al. 2023 (*Progress Measures for Grokking via Mechanistic Interpretability*).

![Grokking run](results/figures/grokking_run1.png)

## What's implemented

Everything in the model is written by hand in PyTorch; only tensors, autograd, and the AdamW optimizer come from the library.

- **Transformer** (`src/model.py`): token + learned positional embeddings, multi-head causal self-attention (Q/K/V, scaling, mask, softmax), ReLU MLP, residual connections, unembedding. No LayerNorm and no biases, matching the original setup. Depth is configurable (`n_layers`).
- **Data** (`src/data.py`): all p² = 12,769 equations, a seeded train/val split, and a validator that checks sizes, overlap, coverage, and labels.
- **Training** (`src/train.py`): full-batch AdamW with weight decay, logging of loss, accuracy, and weight norm, plus periodic checkpoints.
- **Tests** (`tests/`): the dataset is verified, the attention core is checked numerically against PyTorch's `scaled_dot_product_attention`, and causal masking is checked directly.

## Setup

| | |
|---|---|
| Task | `(a + b) mod 113`, input tokens `[a, b, =]`, predict from the `=` position |
| Train / val split | 30% / 70% (seeded) |
| Model | 1 layer, 4 heads, d_model 128, d_mlp 512 (226,048 parameters) |
| Optimizer | AdamW, lr 1e-3, betas (0.9, 0.98), **weight decay 1.0**, full batch |
| Steps | 50,000 |

## Results

**Run 1 groks.** Train accuracy reaches 100% within a few hundred steps, and validation stays near chance for roughly 8,000 steps. Between about step 10,000 and 13,000 validation accuracy jumps to ~99.7%. The weight norm falls sharply over the same window, consistent with weight decay replacing the memorizing solution with a more compact one.

| Run | Embedding init | Loss precision | Steps | Outcome |
|---|---|---|---|---|
| run0 | PyTorch default (std 1), initial weight norm ~125 | float32 | 20,000 | Memorizes, **never generalizes** (val acc ~0), with repeated train-loss spikes |
| run1 | small, std d_model^-0.5, initial weight norm ~23 | float64 | 50,000 | **Groks**, final val acc 0.997 |

![Run 0, no grokking](results/figures/grokking_run0.png)

### What changed between run0 and run1

Two changes were made together:

1. **Smaller embedding init.** `nn.Embedding` defaults to std-1 weights, which gives a starting weight norm around 125. Initializing token and position embeddings with std `d_model ** -0.5` (as in the original grokking setups) starts the model at a norm around 23. The intuition is that weight decay has less to erode before the compact solution can win, but this is a hypothesis here, not something isolated yet.
2. **Cross-entropy in float64.** Once train loss reaches ~1e-6, float32 softmax and Adam become noisy. Run0 shows train loss repeatedly spiking back up by several orders of magnitude, and computing the loss in float64 is meant to remove that source of noise. The model itself stays float32.

Because both changes landed in the same run, **this repo does not yet show which one is responsible** (or whether both are needed). The 2×2 ablation below is meant to answer that.

## Limitations

- Results so far are from a **single seed**. The step at which grokking occurs varies between seeds, so multi-seed runs with error bars are needed before drawing conclusions.
- Final validation accuracy is 0.997, not 1.0, and validation loss flattens near 0.045. I haven't yet investigated why.
- Run0 and run1 also differ in length (20k vs 50k steps). Run0's flat validation curve and instabilities make it unlikely that more steps alone would have helped, but this hasn't been tested.

## Planned work

- [ ] Multi-seed runs of the grokking configuration, with error bars on the jump step
- [ ] 2×2 ablation: embedding init (default vs small) × loss precision (float32 vs float64), at equal step counts
- [ ] Fourier analysis of the learned embeddings (the paper predicts a few key frequencies)
- [ ] Ablations: weight decay, train fraction, different primes
- [ ] Depth experiment: 1 vs 2 vs 4 layers, comparing parameter counts fairly

## Usage

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python -m pytest -v                    # data and model tests
python -m src.train                    # trains; writes results/<run>/log.json and checkpoints
python notebooks/plot_run.py run1      # plots a finished run into results/figures/
```

## Structure

```
src/
  data.py       dataset generation, split, validation
  model.py      from-scratch transformer
  train.py      training loop, logging, checkpoints
  analysis.py   Fourier analysis (in progress)
tests/          dataset tests, attention-vs-PyTorch test
notebooks/      plotting and exploration scripts
results/        logs and figures (checkpoints are git-ignored)
```