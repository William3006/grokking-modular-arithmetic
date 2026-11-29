# Grokking in a one-layer transformer: reproduction and Fourier analysis

I implemented a small decoder-only transformer from scratch in PyTorch, trained it on modular addition, and reproduced **grokking**: the model memorizes its training set within a few hundred steps, and only thousands of steps later does it suddenly generalize to unseen pairs. I then analysed the trained model in Fourier space to see what it learned. This report covers the setup, the mathematics behind the analysis, and the results.

Based on Power et al. (2022) and Nanda et al. (2023); see References.

## 1. Task and setup

The model sees the tokens `[a, b, =]` and must output `(a + b) mod p` at the `=` position, with `p = 113`. There are `p² = 12,769` possible equations. A seeded random 30% of them (3,830) are used for training and the remaining 70% for validation, so validation accuracy measures whether the model learned the rule rather than memorized examples.

| | |
|---|---|
| Model | 1 layer, 4 heads, d_model 128, d_mlp 512, ReLU MLP, learned positional embeddings, no LayerNorm, no biases (226,048 parameters) |
| Optimizer | AdamW, lr 1e-3, betas (0.9, 0.98), weight decay 1.0, full batch |
| Loss | cross-entropy, computed in float64 on float32 logits |
| Initialization | token and position embeddings drawn with std `d_model^-0.5` |
| Training length | 50,000 steps |

Everything in the model (attention, MLP, residual stream, embeddings) is written by hand. Only tensors, autograd, and the AdamW optimizer come from PyTorch. The attention core is tested numerically against `torch.nn.functional.scaled_dot_product_attention`, and the causal mask is tested directly.

## 2. Mathematical background

### 2.1 The algorithm the model is expected to learn

Nanda et al. report that networks trained on modular addition implement a Fourier-based algorithm. For a frequency index `k` let `w = 2πk/p`. The model embeds each number `a` as the pair `(cos(wa), sin(wa))` for a few key values of `k`. The angle-addition identities

$$\cos(w(a+b)) = \cos(wa)\cos(wb) - \sin(wa)\sin(wb)$$
$$\sin(w(a+b)) = \sin(wa)\cos(wb) + \cos(wa)\sin(wb)$$

let the network compute the embedding of `a + b` using only products of the embeddings of `a` and `b`. Multiplication is exactly what the MLP's nonlinearity can provide. To read out the answer, the logit for a candidate `c` at frequency `w` is

$$\cos(w(a+b-c)) = \cos(w(a+b))\cos(wc) + \sin(w(a+b))\sin(wc),$$

which equals 1 when `c ≡ a + b (mod p)` and is smaller otherwise. Summing over several key frequencies makes the peak at the correct answer sharp.

My analysis tests the part of this story that lives in the embeddings and the unembedding (sections 4.3 to 4.6); the multiplication step carried out by attention and the MLP is as described by Nanda et al.

### 2.2 Why the Fourier basis

The functions `χ_k(a) = e^{2πika/p}` are the *characters* of the cyclic group `Z_p`: they satisfy `χ_k(a + b) = χ_k(a) χ_k(b)`, which turns addition into multiplication. They form an orthogonal basis of the functions on `Z_p`, and the discrete Fourier transform is the change of basis into it:

$$\hat f(k) = \sum_{a=0}^{p-1} f(a)\, e^{-2\pi i k a / p}.$$

Because the task is addition in `Z_p`, this is the basis in which the structure of the problem is simplest, which is why a sparse spectrum is a natural thing to look for. For real-valued `f`, `\hat f(p-k)` is the complex conjugate of `\hat f(k)`, so frequencies `k` and `p - k` carry equal energy and I merge them in all plots and tables below.

### 2.3 Energy per frequency (Parseval)

The DFT preserves total energy:

$$\sum_{a} |f(a)|^2 = \frac{1}{p} \sum_{k} |\hat f(k)|^2 .$$

For the token embedding matrix `W ∈ R^{p×d}` I define the power at frequency `k` as the sum over the `d` columns of `|\hat W_{·j}(k)|²`, normalized to sum to 1 over all `k`. By Parseval this is the fraction of the embedding's total energy at that frequency, which makes "top-5 frequencies hold 90% of the energy" a meaningful statement.

### 2.4 The uncertainty principle on `Z_p`

For prime `p`, a nonzero function `f` on `Z_p` satisfies (Tao, 2005)

$$|\operatorname{supp} f| + |\operatorname{supp} \hat f| \ge p + 1.$$

So a function supported on a handful of frequencies must be nonzero at almost every position. This matches the picture in section 4.6, where each number's embedding is spread across the whole table while the spectrum is sparse. The theorem concerns exact supports, and the trained spectra are only approximately sparse, so I use it as intuition, not as a statement about the trained weights. Primality matters: for composite `n` the bound fails.

![Uncertainty principle demo](../results/figures/uncertainty_demo.png)

`notebooks/uncertainty_demo.py` illustrates it with $f(a) = \cos(2\pi \cdot 16a/113) + \cos(2\pi \cdot 18a/113) + \cos(2\pi \cdot 53a/113)$, using three of the frequencies found in `run1`. Its spectrum is supported on 6 frequencies, so the bound forces it to be nonzero at no fewer than 108 of the 113 positions, and the plot shows it spread across the whole table.

## 3. Methods

All runs use the configuration in section 1. The seed controls both the weight initialization and which 30% of equations go into the training set. Training logs loss, accuracy, and the L2 norm of all weights every 200 or 500 steps, and checkpoints are saved periodically so the model can be analysed during training.

Fourier analysis operates on checkpoints:

- **Spectrum:** DFT of the token-embedding matrix along the number axis, with the `=` row excluded, energy merged over `k` and `p - k`.
- **Frequency ablation:** the embedding is filtered in Fourier space, either keeping only the top-`n` frequencies or removing them, and validation loss and accuracy are measured with all other weights unchanged.
- **Unembedding spectrum:** the same DFT applied to the unembedding matrix, indexed by the answer `c`.
- **Geometry:** for a key frequency, the part of the embedding at that frequency is isolated, its two strongest directions are found by SVD, and the numbers `0..p-1` are plotted in that plane.

## 4. Results

### 4.1 Grokking

![Training curves for run1](../results/figures/grokking_run1.png)

In the main run (`run1`), training accuracy reaches 100% within a few hundred steps while validation accuracy stays near zero for roughly 8,000 steps. Between about step 10,000 and 13,000 validation accuracy rises to about 99.7%, and validation loss falls by several orders of magnitude over the same window. The L2 norm of the weights peaks near 59 early in training, declines slowly to about 48 during the plateau, then drops sharply to about 30 as validation accuracy jumps and stays flat afterwards. This is consistent with the explanation in the literature that weight decay gradually removes the memorizing solution in favour of a more compact one.

Final validation accuracy is 0.997 and final validation loss is about 0.045.

### 4.2 A run that did not grok

![Training curves for run0](../results/figures/grokking_run0.png)

My first run (`run0`, 20,000 steps) memorized the training set but never generalized: validation accuracy stayed near zero, and training loss repeatedly spiked back up by several orders of magnitude after having fallen to about 1e-6. Its starting weight norm was about 125, against about 23 for `run1`.

`run1` differed from `run0` in two ways at once: the embeddings were initialized with a smaller scale (`d_model^-0.5`, instead of PyTorch's default std of 1), and the loss was computed in float64. It also ran for longer (50,000 steps), though `run0`'s flat validation curve and instabilities make it unlikely that length alone was the difference. **Because the changes were made together, I cannot say which one (or whether both) allowed the model to grok.** Two plausible explanations are that a smaller initial norm leaves weight decay less to erode, and that float32 precision becomes a problem once the loss is around 1e-6; both are hypotheses.

### 4.3 The spectrum sharpens during training

![Embedding spectrum at four training steps](../results/figures/fourier_run1.png)

Plotting the embedding spectrum at four checkpoints shows the transition. At step 2,000 (memorizing) the energy is spread almost evenly across frequencies. At step 8,000, with validation accuracy still low, small peaks are already visible. At step 12,000, inside the jump, the peaks are clear. At step 50,000 a handful of frequencies hold nearly all the energy. The peaks appear before the jump in validation accuracy, which fits the view that the generalizing structure forms gradually during the plateau.

At step 50,000 the top frequencies of `run1` are `{15, 16, 18, 30, 53}`, and the top four (15, 16, 18, 53) hold 90% of the embedding energy.

### 4.4 Frequency ablation

Filtering the token embedding at step 50,000 (baseline validation accuracy 0.997, loss 0.045):

| n | frequencies | energy | keep: acc / loss | remove: acc / loss |
|--:|---|--:|--:|--:|
| 1 | 53 | 0.28 | 0.061 / 27.33 | 0.287 / 14.44 |
| 2 | 16, 53 | 0.55 | 0.179 / 12.51 | 0.078 / 30.23 |
| 3 | 16, 18, 53 | 0.80 | 0.540 / 3.26 | 0.024 / 39.44 |
| 4 | 15, 16, 18, 53 | 0.90 | 0.755 / 1.28 | 0.011 / 45.47 |
| 5 | 15, 16, 18, 30, 53 | 0.91 | 0.853 / 0.93 | 0.010 / 45.63 |
| 8 | 15, 16, 18, 23, 30, 38, 45, 53 | 0.93 | 0.916 / 0.55 | 0.012 / 45.67 |

*Remove* deletes the listed frequencies and keeps the rest; *keep* does the opposite. Chance accuracy is about 0.009, and a uniform guess gives a loss of about 4.7.

These frequencies are **necessary**: removing the top four sends accuracy to chance and the loss to about 45, far above the loss of a uniform guess, so the model becomes confidently wrong. They are **only partly sufficient**: keeping just the top four recovers 0.755 accuracy and keeping eight recovers 0.916, short of the full model. The recovery is gradual, with each additional frequency (each holding about 1% of the energy) improving accuracy by a few points. This filters only the input embedding, and the rest of the network was not retrained, so some loss is expected even if these frequencies are the core of the mechanism.

### 4.5 Input and output agree

The unembedding matrix has its top five frequencies at `{15, 16, 18, 30, 53}`, the same set as the embedding, and holds 98% of its energy there. The model reads numbers in and writes answers out through the same small set of frequencies, as the algorithm in section 2.1 predicts.

### 4.6 Geometry of the embeddings

![Embeddings projected onto key frequencies](../results/figures/waves_run1.png)

Projecting the embedding onto the 2D subspace of a key frequency places the 113 numbers on a near-perfect circle for `k = 16`, `18`, and `53`, with each coordinate a clean sinusoid in `a`. Frequency 15 is different: its second direction is nearly empty, so it appears as a flattened ellipse, which suggests the model uses mainly one phase of this frequency. It was also the weakest of the top four by energy. Adding it to the "keep" set still raised accuracy from 0.54 to 0.755, so it contributes.

### 4.7 Five seeds

I repeated the main configuration with seeds 0 to 4. Each seed changes both the initialization and the train/validation split. Seed 0 is the same configuration as `run1` and reproduces its key frequencies.

| seed | step at which val acc first ≥ 0.95 | key frequencies (top 5) | top-5 energy |
|--:|--:|---|--:|
| 0 | 12,400 | 15, 16, 18, 30, 53 | 0.91 |
| 1 | 7,200 | 16, 30, 38, 53, 55 | 0.99 |
| 2 | 20,400 | 21, 33, 40, 42, 48 | 0.98 |
| 3 | 9,400 | 4, 8, 10, 20, 25 | 0.99 |
| 4 | 5,000 | 16, 19, 37, 38, 39 | 0.98 |

![Validation accuracy across seeds](../results/figures/seeds.png)

All five seeds grokked, with the jump landing anywhere between step 5,000 and 20,400 (mean about 10,900), so the timing of grokking varies a lot between seeds. Every seed ends with a sparse embedding spectrum (91% to 99% of the energy in five frequencies), but the sets of frequencies are almost entirely different from seed to seed. The sparse structure is therefore the robust outcome, and which frequencies are chosen appears to be arbitrary. Seeds 0 and 1 share three of their five frequencies, which is more overlap than I would expect by chance for two random sets, but with five seeds I do not draw a conclusion from it.

![Embedding spectra across seeds](../results/figures/fourier_seeds.png)

## 5. Scope and caveats

- Five seeds is a small sample, and each seed changes both the initialization and the data split, so the spread in grokking time reflects both.
- The comparison between `run0` and `run1` shows that the setup matters, but because two changes were made together it does not identify which one is responsible.
- The frequency ablation filters only the input embedding and leaves the rest of the network as trained, so it is a conservative measure of what those frequencies alone can do.
- The analysis covers the embedding and unembedding. The account of how attention and the MLP use these features comes from Nanda et al.
- Final validation accuracy is 0.997, not 1.0.

## References

- Power, Burda, Edwards, Babuschkin, Misra. *Grokking: Generalization Beyond Overfitting on Small Algorithmic Datasets.* 2022.
- Nanda, Chan, Lieberum, Smith, Steinhardt. *Progress Measures for Grokking via Mechanistic Interpretability.* ICLR 2023.
- Tao. *An uncertainty principle for cyclic groups of prime order.* Mathematical Research Letters, 2005.