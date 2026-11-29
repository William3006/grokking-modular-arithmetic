# Grokking on Modular Addition

A from-scratch implementation of a small decoder-only transformer (no `nn.Transformer`, no Hugging Face), trained on `(a + b) mod 113`. It reproduces **grokking**, where the model memorizes the training set almost immediately and only much later generalizes to unseen pairs, and analyses the trained model in Fourier space to see what it learned.

Based on Power et al. 2022 (*Grokking: Generalization Beyond Overfitting on Small Algorithmic Datasets*) and Nanda et al. 2023 (*Progress Measures for Grokking via Mechanistic Interpretability*). The full write-up, including the maths, is in [`docs/report.md`](docs/report.md).

![Grokking run](results/figures/grokking_run1.png)

## Results

- **Grokking reproduced.** Train accuracy hits 100% within a few hundred steps while validation stays near chance; between roughly steps 10,000 and 13,000 validation accuracy jumps to 99.7% and the weight norm drops sharply at the same time.
- **5 of 5 seeds grokked**, with the jump (first step at val accuracy ≥ 0.95) anywhere between step 5,000 and 20,400.
- **The embedding goes from diffuse to sparse in Fourier space.** At step 2,000 the energy is spread across all frequencies; by step 50,000 four frequencies (15, 16, 18, 53) hold 90% of it, and the unembedding concentrates on the same set.
- **Those frequencies are necessary.** Removing the top four from the embedding drops validation accuracy from 0.997 to chance (0.011). Keeping only them recovers 0.755, and keeping eight recovers 0.916.
- **Different seeds pick different frequencies.** Every seed ends up sparse (91% to 99% of the energy in five frequencies), but the sets are almost entirely different, so the sparsity is robust and the choice of frequencies is arbitrary.

![Embedding spectrum during training](results/figures/fourier_run1.png)

![Validation accuracy across seeds](results/figures/seeds.png)

### A run that did not grok

My first run (`run0`) memorized the training set but never generalized, and its training loss repeatedly spiked back up.

| Run | Embedding init | Loss precision | Steps | Outcome |
|---|---|---|---|---|
| run0 | PyTorch default (std 1), initial weight norm ~125 | float32 | 20,000 | Memorizes, never generalizes |
| run1 | std `d_model^-0.5`, initial weight norm ~23 | float64 | 50,000 | Groks, final val acc 0.997 |

![Run 0, no grokking](results/figures/grokking_run0.png)

The two runs differ in both the embedding init and the loss precision (and length), so this repo shows that the setup matters but does not identify which change is responsible.

## What's implemented

Everything in the model is written by hand in PyTorch; only tensors, autograd, and the AdamW optimizer come from the library.

- **Transformer** (`src/model.py`): token and learned positional embeddings, multi-head causal self-attention (Q/K/V, scaling, mask, softmax), ReLU MLP, residual connections, unembedding. No LayerNorm and no biases. Depth is configurable (`n_layers`).
- **Data** (`src/data.py`): all 12,769 equations, a seeded train/val split, and a validator that checks sizes, overlap, coverage, and labels.
- **Training** (`src/train.py`): full-batch AdamW with weight decay, logging of loss, accuracy, and weight norm, and periodic checkpoints.
- **Analysis** (`src/analysis.py`): embedding and unembedding spectra, Fourier-space ablation, and a rebuilt train/val split for any run.
- **Tests** (`tests/`): the dataset is verified, the attention core is checked numerically against PyTorch's `scaled_dot_product_attention`, and causal masking is checked directly.

## Setup

| | |
|---|---|
| Task | `(a + b) mod 113`, input tokens `[a, b, =]`, predict from the `=` position |
| Train / val split | 30% / 70%, seeded |
| Model | 1 layer, 4 heads, d_model 128, d_mlp 512 (226,048 parameters) |
| Optimizer | AdamW, lr 1e-3, betas (0.9, 0.98), weight decay 1.0, full batch |
| Steps | 50,000 |

## Usage

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python -m pytest -v                          # data and model tests
python -m src.train                          # train one run; writes results/<run>/
python -m experiments.seeds                  # 5-seed sweep into results/seed0 .. seed4

python notebooks/plot_run.py run1            # training curves for a finished run
python notebooks/seed_summary.py             # jump step per seed + overlay plot
python notebooks/plot_fourier.py run1        # embedding spectrum over training
python notebooks/ablate_fourier.py run1      # keep/remove top-n frequencies
python notebooks/check_unembed.py run1       # unembedding spectrum vs embedding
python notebooks/plot_waves.py run1          # embeddings as circles and sinusoids
python notebooks/compare_seeds.py            # key frequencies per seed
python notebooks/uncertainty_demo.py         # uncertainty principle on Z_113
```

## Structure

```
src/            data.py, model.py, train.py, analysis.py
tests/          dataset tests, attention-vs-PyTorch test, shape tests
experiments/    seed sweep
notebooks/      plotting and analysis scripts
docs/           report.md
results/        logs and figures (checkpoints are git-ignored)
```