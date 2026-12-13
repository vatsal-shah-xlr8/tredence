# Self-pruning neural network in NumPy

Train a Fashion-MNIST classifier, remove connections during training, and measure what pruning costs in accuracy and what it saves in inference work. The project implements reverse-mode autodiff, a mini-batch training loop, Adam, pruning, and sparse inference from scratch.

| Result | Measured outcome |
| --- | --- |
| **90% sparsity** | **45,735 of 50,816** weights were exactly zero. The dense, magnitude-pruned, and Fisher-pruned models scored **84.51%, 84.21%, and 83.87%** test accuracy on seed 7. |
| **Real inference cost** | The sparse forward path used **90% fewer weight multiplications** and **79.6% fewer array bytes**, with identical test predictions. Dense NumPy had lower measured latency. |
| **Matched comparison** | At the same 90% budget, magnitude beat Fisher by **0.407 percentage points on average** over ten paired seeds. |

[Design and derivations](DESIGN.md) · [Detailed experiment walkthrough](README_EXPERIMENTS.md) · [Results index](results/README.md)

## Quick start

From the repository root, use the verified environment of **Python 3.14.10**, **NumPy 2.5.5**, and **Matplotlib 3.11.2**. Dependencies are pinned in [requirements.txt](requirements.txt).

```sh
python3.14 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/download_fashion_mnist.py
```

The downloader verifies SHA-256 checksums for all four official Fashion-MNIST files. For an offline run, pass your local dataset directory with `--fashion-mnist-dir`. Training and inference use NumPy and the standard library. Matplotlib generates the plots. Scikit-learn is allowed only for loading a standard dataset and is unused here.

## Run a command and find its output

Each experiment writes the raw metrics and automatically renders a PNG beside them. The links below open the saved reference outputs. Re-running a command writes a fresh CSV and PNG to its output location.

| Run | Command | Where to see the output |
| --- | --- | --- |
| Download dataset | `python scripts/download_fashion_mnist.py` | The terminal reports checksum verification. Files go to `data/fashion_mnist/`. |
| Compare hand-calculated values | `python checking.py` | The terminal prints the forward result and weight gradients. |
| **Part 1 · Gradient checks** | `python -m unittest discover -s tests -p 'test_autodiff.py' -v` | Test names and pass/fail status in the terminal. |
| Part 1 · Masking and revival | `python -m unittest discover -s tests -p 'test_pruning.py' -v` | Masking and revival test results in the terminal. |
| Part 2 · Spiral baseline | `python -m sparseml.train` | Initial and final metrics in the terminal. [CSV](results/spiral/learning_curve.csv) · [Chart](results/spiral/learning_curve.png) |
| **Part 2 · Fashion-MNIST** | `python -m sparseml.train.fashion_mnist --fashion-mnist-dir data/fashion_mnist` | Official test accuracy and initial/final epoch metrics in the terminal. [CSV](results/fashion_mnist/dense_baseline/learning_curve.csv) · [Chart](results/fashion_mnist/dense_baseline/learning_curve.png) |
| **Part 3 · Self-pruning** | `python -m sparseml.train.pruned_fashion_mnist --fashion-mnist-dir data/fashion_mnist` | Test accuracy and sparsity for each method in the terminal. [Summary and three learning curves](results/fashion_mnist/part3/) |
| **Part 4 · Pareto sweep and plot** | `python -m sparseml.train.pareto --fashion-mnist-dir data/fashion_mnist` | Accuracy and sparsity for each setting in the terminal. [CSV](results/fashion_mnist/pareto/sparsity_accuracy.csv) · [Chart](results/fashion_mnist/pareto/sparsity_accuracy.png) |
| Part 4 · Inference cost | `python -m sparseml.train.benchmark_sparse --fashion-mnist-dir data/fashion_mnist` | Prediction parity and output folder in the terminal. [CSV](results/fashion_mnist/inference_cost/cost.csv) · [Chart](results/fashion_mnist/inference_cost/cost.png) |
| Part 4 · Paired seeds | `python -m sparseml.train.compare_seeds --fashion-mnist-dir data/fashion_mnist` | Per-seed test accuracy and comparison statistics in the terminal. [CSV](results/fashion_mnist/baseline_comparison/paired_accuracy.csv) · [Chart](results/fashion_mnist/baseline_comparison/paired_accuracy.png) |
| Single-weight removal check | `python -m sparseml.train.fidelity --fashion-mnist-dir data/fashion_mnist` | Per-layer rank correlations in the terminal. [CSV](results/fashion_mnist/score_fidelity/single_removals.csv) · [Chart](results/fashion_mnist/score_fidelity/single_removals.png) |
| **Everything** | `sh scripts/reproduce.sh` | All logs in the terminal. Fresh CSVs, JSON summaries, and PNGs in `results/reproduced/`. |

### Redraw charts from existing results

```sh
sh scripts/plot_results.sh
```

Experiment commands already generate charts. Use this standalone command to redraw saved metrics without training again. To redraw a separate reproduction, run `sh scripts/plot_results.sh results/reproduced`. See the [results index](results/README.md) for direct links to all nine CSV and PNG pairs.

The full script fixes CPU thread limits, uses explicit seeds, and writes to the separate `results/reproduced/` directory. The baseline and sweep use seed **7**. The paired comparison uses seeds **10–19** and bootstrap seed **2026**. Latency is measured again on each run and varies by machine.

## How the model trains and prunes

The Part 2 baseline is a **784 → 64 → 10** ReLU MLP trained for 20 epochs on 12,000 Fashion-MNIST images, with 2,000 validation images and the official 10,000-image test set. Adam updates batches of up to 128 examples. The hidden layer uses He initialization, the output layer uses variance `1/fan-in`, and all biases start at zero. The baseline finished with finite values, **86.20% validation accuracy**, and **84.51% test accuracy**. [Learning curve](results/fashion_mnist/dense_baseline/learning_curve.png) · [Raw CSV](results/fashion_mnist/dense_baseline/learning_curve.csv)

### 1. Rank connections by estimated removal cost

Removing weight `wᵢ` changes that coordinate by `−wᵢ`. A second-order Taylor expansion gives the local loss change:

```text
Δloss ≈ −gᵢ wᵢ + ½ Hᵢᵢ wᵢ²
score = ½ wᵢ² × mean(per-example gradientᵢ²)
```

Near a stationary point, the mean gradient `gᵢ` is small. We drop the first-order term and use the empirical Fisher, the mean squared per-example gradient, as a proxy for diagonal curvature `Hᵢᵢ`. The score can distinguish two weights of the same size when their loss sensitivities differ. Squaring **before** averaging prevents opposing gradients from cancelling. The implementation also undoes the batch-mean loss scaling before squaring. [Scoring code](sparseml/prune/criteria.py) · [Derivation and checks](DESIGN.md#1-why-the-importance-score-estimates-removal-cost)

In a 256-weight diagnostic, we removed one connection at a time and measured the actual validation loss change. Fisher ranked removals better in the output layer (**0.314 vs. 0.202** Spearman), while magnitude did better in the hidden layer (**0.153 vs. 0.013**). The equal-per-layer pooled result was **0.261 vs. 0.245** for Fisher and magnitude. This measures individual removals at one checkpoint. The retrained comparison below measures what happens when we remove many weights together. [Diagnostic plot](results/fashion_mnist/score_fidelity/single_removals.png) · [Raw removals](results/fashion_mnist/score_fidelity/single_removals.csv)

### 2. Prune gradually and leave time to recover

Train dense for three epochs and make the first cut **after epoch 3**. Rank active connections globally and increase the cumulative removal budget with `1 − (1 − progress)³`. The ramp front-loads removals and makes later cuts smaller. The final cut is **after epoch 15**, leaving **five recovery epochs** for the remaining weights to adapt. [Schedule and budget code](sparseml/prune/policy.py)

### 3. Mask honestly and enforce the budget

The forward path uses exactly zero at masked positions. With the mask fixed, the chain rule also gives exactly zero gradient for each masked stored weight. Changing the mask zeros the stored weight and records the change. Before the next update, Adam resets both moments and the per-weight bias-correction count for affected coordinates. A revived coordinate starts from zero and uses `t = 1` on its first fresh update. The experiment keeps the masks monotonic. [Masking code](sparseml/engine/parameter.py) · [Adam code](sparseml/nn/optim.py) · [Revival tests](tests/test_part3.py)

The 90% budget rounds up to **45,735 exact zeros** across the two weight matrices, excluding biases. On seed 7, that cost magnitude **0.30 percentage points** and Fisher **0.64 percentage points** versus the dense model. [Run summary](results/fashion_mnist/part3/summary.json)

## Part 4 evidence

### 1. Sparsity–accuracy Pareto curve

The x-axis is achieved sparsity measured from stored zeros. The y-axis is final accuracy on the official test set. Train and pruning settings are matched across the five budgets.

| Target | Exact zeros | Dense accuracy | Magnitude accuracy | Fisher accuracy |
| ---: | ---: | ---: | ---: | ---: |
| 0% | 0 | 84.51% | — | — |
| 50% | 25,408 | — | 85.03% | 84.59% |
| 75% | 38,112 | — | 84.69% | 84.39% |
| 90% | 45,735 | — | 84.21% | 83.87% |
| 95% | 48,276 | — | 82.70% | 83.33% |

![Fashion-MNIST official test accuracy versus exact-zero sparsity](results/fashion_mnist/pareto/sparsity_accuracy.png)

The green frontier connects measured points for which no other tested configuration improves one metric without giving up the other. [Raw sweep CSV](results/fashion_mnist/pareto/sparsity_accuracy.csv)

### 2. Real inference cost

Both inference paths use **the same 90%-pruned weights** and agree on all 10,000 official test predictions. The dense path multiplies by stored zeros. The sparse path gathers and multiplies only nonzero weights. [Sparse forward code](sparseml/nn/sparse_inference.py)

| Measurement | Dense, zero-filled | Sparse, skips zeros |
| --- | ---: | ---: |
| Weight multiplications per image | 50,816 | **5,081** |
| Inference array payload | 407,120 bytes | **83,088 bytes** |
| Median latency, batch 1 | **5.49 µs** | 19.77 µs |
| Median latency, batch 128 | **62.96 µs** | 1,060.29 µs |

The sparse path does less weight arithmetic and stores fewer bytes, including its index arrays. Its gathers and reductions cost enough time that dense NumPy was faster at both measured batch sizes. Array payload is the measurement of in-memory model arrays. [Cost plot](results/fashion_mnist/inference_cost/cost.png) · [Raw CSV](results/fashion_mnist/inference_cost/cost.csv) · [Timing samples and protocol](results/fashion_mnist/inference_cost/timing_samples.json)

### 3. Magnitude baseline and variation across seeds

At 90% sparsity, compare each Fisher run with a magnitude run that shares its data split, initial weights, batch order, and pruning schedule. Exclude exploratory seed 7 and use ten fresh pairs.

| Method | Mean official test accuracy | Across-seed sample SD |
| --- | ---: | ---: |
| Magnitude | **84.396%** | 0.204 percentage points |
| Fisher | 83.989% | 0.305 percentage points |

Magnitude won **9 of 10 pairs**. Fisher minus magnitude averaged **−0.407 percentage points**, with a paired 95% bootstrap interval of **[−0.642, −0.192]** and an exact two-sided sign-flip **p = 0.0078** under the sign-symmetric null. The gap varied by seed, and the paired evidence favors magnitude for this model and budget on the shared test split. [Paired plot](results/fashion_mnist/baseline_comparison/paired_accuracy.png) · [Raw seed results](results/fashion_mnist/baseline_comparison/paired_accuracy.csv) · [Statistics](results/fashion_mnist/baseline_comparison/summary.json)

### 4. Falsifiable claim

> At 90% Fashion-MNIST weight sparsity, empirical-Fisher pruning improves mean official test accuracy over magnitude pruning by **less than 0.50 percentage points** under this training protocol.

The decision rule, recorded before running seeds 10–19, required the one-sided 95% paired bootstrap upper bound to fall below **+0.50 points**. It was **−0.224 points**, which supports the claim. A fresh matched experiment showing a reliably larger gain could challenge it. [Claim and decision rule](results/fashion_mnist/baseline_comparison/claim.md)

## Source map

| Directory | Contents |
| --- | --- |
| [sparseml/engine/](sparseml/engine/) | Reverse-mode autodiff, broadcasting, softmax cross-entropy, and masked parameters |
| [sparseml/nn/](sparseml/nn/) | Layers, Adam, momentum SGD, and sparse inference |
| [sparseml/prune/](sparseml/prune/) | Empirical Fisher scoring, cubic scheduling, and exact budgets |
| [sparseml/train/](sparseml/train/) | Dataset loaders, mini-batch training, sweeps, and benchmarks |
| [tests/](tests/) | Finite differences, masking and revival, Fisher scoring, and sparse inference parity |
