# Detailed experiment walkthrough

[Submission README](README.md) · [Design answers](DESIGN.md)

A NumPy project that builds an autodiff engine, trains a small classifier, and measures how much accuracy it keeps when 90% of its weights are pruned.

## Reproduce from a fresh clone

Run these commands from the repository root. The reference environment uses **Python 3.14.10**, **NumPy 2.5.5**, and **Matplotlib 3.11.2**. Training, autodiff, pruning, and inference use NumPy and the Python standard library. Matplotlib generates the plots. The assignment allows scikit-learn only for loading a standard dataset, and this repository loads the IDX files directly.

```sh
python3.14 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
sh scripts/reproduce.sh
```

The script downloads and verifies the four [official Fashion-MNIST files](https://github.com/zalandoresearch/fashion-mnist#get-the-data), runs the test suite, then regenerates metrics and charts in `results/reproduced/`. It keeps the reference artifacts separate. See the [results index](results/README.md) for the published CSVs and plots.

For an offline run with existing files, pass the data directory and optionally an output directory.

```sh
python scripts/download_fashion_mnist.py --output-dir /path/to/fashion-mnist --verify-only
sh scripts/reproduce.sh /path/to/fashion-mnist /tmp/tredence-reproduced
```

The download helper records the expected SHA-256 for each file and reuses a verified copy. The script sets CPU thread limits and uses seed 7 for the baselines, Pareto sweep, and inference model, seeds 10–19 for the matched comparison, and seed 2026 for its bootstrap. Exact-zero counts and integer test-correct counts are the primary reproducibility checks. Low-order differences in loss can vary with the NumPy build and CPU math library. Wall-clock latency is a new measurement on each machine.

## 1. Verify the autodiff engine

```sh
python -m unittest discover -s tests -v
```

### Autodiff

`Tensor` stores a read-only value, parent tensors, and a function that propagates an incoming gradient to its parents. `backward()` traverses the graph in reverse topological order and adds every gradient contribution to shared parents. It sums across axes that NumPy broadcast during the forward pass. Each call computes fresh contributions and accumulates them in `.grad`. A non-scalar output takes an explicit seed of the same shape. ReLU uses a derivative of zero at the origin.

`softmax_cross_entropy` takes a batch of logits and integer class IDs. It subtracts the maximum logit from each row before exponentiating and computes the loss in log space.

### Masking and momentum

A parameter's trainable leaf is used through `parameter.tensor()`. A false mask entry gives an effective value of zero and a zero derivative with respect to the underlying weight. Use `parameter.set_mask(...)` to choose which connections are active.

Change masks between training steps. Each mask change or optimizer update creates a fresh leaf. Existing graphs keep their forward values and can backpropagate into their own leaves. Revival starts the weight at zero and clears its momentum before the next update. Momentum SGD tracks per-coordinate mask changes, including prune-and-revive cycles that happen between optimizer steps.

## 2. Train the default spiral model

Run the default spiral baseline from the repository root. Both dataset entry points share the training loop in `sparseml/train/loop.py`.

```sh
python -m sparseml.train
```

The baseline uses a 2 → 32 → 32 → 2 MLP on two synthetic spirals. The first two linear layers use ReLU and the final layer emits two raw logits. Training uses 1,200 examples, an independently generated validation set of 300 examples, seed 7, shuffled batches of up to 64, and 100 epochs. Adam uses learning rate 0.005, betas 0.9 and 0.999, and epsilon 1e-8. Train and validation metrics are measured with frozen epoch-end weights. Accuracy is the fraction of examples whose largest logit belongs to the correct class.

### Weight initialization

Use independent zero-mean weights. For each preactivation, the expected second moment scales approximately as fan-in × weight variance × input second moment. ReLU keeps half the second moment for symmetric preactivations. The hidden layers therefore use He normal initialization with variance 2/fan-in. The output layer uses variance 1/fan-in because it has no following ReLU. All biases start at zero.

### Learning curve and stability

| Epoch | Train loss | Train accuracy | Validation loss | Validation accuracy |
| --- | ---: | ---: | ---: | ---: |
| 0 | 0.661975 | 55.42% | 0.691498 | 49.67% |
| 10 | 0.028396 | 100.00% | 0.030191 | 100.00% |
| 25 | 0.001426 | 100.00% | 0.001391 | 100.00% |
| 50 | 0.000284 | 100.00% | 0.000266 | 100.00% |
| 100 | 0.000060 | 100.00% | 0.000055 | 100.00% |

[Per-epoch metrics](results/spiral/learning_curve.csv) and [learning curve plot](results/spiral/learning_curve.png). The 100-epoch run completed all 1,900 mini-batch updates with finite logits, loss, active gradients, and weights. The accuracy is for this synthetic benchmark and seed.

### Adam after revival

The mask blocks the forward contribution and the weight gradient. Adam also clears stale first and second moments and resets the bias-correction step count for each changed coordinate. A revived coordinate therefore takes the same update as a fresh Adam coordinate receiving the same gradient. Other coordinates retain their optimizer state. The revival test covers a prune-and-revive cycle between calls to `step()`.

## 3. Train the dense Fashion-MNIST model

Train on real 28×28 grayscale clothing images with the same NumPy engine and Adam. Use a directory containing `train-images-idx3-ubyte.gz`, `train-labels-idx1-ubyte.gz`, `t10k-images-idx3-ubyte.gz`, and `t10k-labels-idx1-ubyte.gz`.

```sh
python -m sparseml.train.fashion_mnist --fashion-mnist-dir data/fashion_mnist
```

The download and verification step above supplies the four official files. The loader flattens the pixels and scales them to [0, 1]. Seed 7 selects 12,000 training and 2,000 disjoint validation images from the official training split. The 784 → 64 → 10 MLP uses a ReLU hidden layer, Adam at 0.001, batches of up to 128, and 20 epochs. The official 10,000-image test split is evaluated after training.

| Split | Final loss | Final accuracy |
| --- | ---: | ---: |
| Training | 0.2916 | 89.66% |
| Validation | 0.3867 | 86.20% |
| Official test | 0.4347 | 84.51% |

Training completed all 1,880 updates with finite values. [Per-epoch metrics](results/fashion_mnist/dense_baseline/learning_curve.csv) and [learning curve plot](results/fashion_mnist/dense_baseline/learning_curve.png).

## 4. Compare pruning methods on Fashion-MNIST

```sh
python -m sparseml.train.pruned_fashion_mnist --fashion-mnist-dir data/fashion_mnist
```

The command trains dense, magnitude-pruned, and empirical-Fisher-pruned versions of the same Part 2 MLP. Each arm uses seed 7, the same training and validation split, initial weights, shuffled mini-batches, and 20 epochs. The two pruning arms start after epoch 3, reach their final mask after epoch 15, and train five more epochs with that mask. The cubic ramp removes more weights early and tapers near the final budget.

Removing a weight `w` changes that coordinate by `-w`. A second-order Taylor expansion estimates the resulting loss change as `-g*w + 0.5*H_ii*w**2`. Near a stationary point the mean gradient is small. We drop that first-order term and use the empirical Fisher `mean(per_example_gradient**2)` as a diagonal curvature proxy. Each pruning event scores 512 fixed training examples. A calibration batch uses `(X**2).T @ (D**2) / B`, where `D = B * output.grad` undoes the mean loss scaling. This is a local single-weight estimate and ignores interactions among jointly removed weights. The measured criterion comparison shows how well each ranking worked in this run.

The exact-zero count is measured from stored weight values. The budget covers both linear weight matrices and excludes biases. Masks stay monotonic in this experiment. The underlying Adam still supports safe revival with fresh moments and a per-weight bias-correction count.

| Method | Exact zeros | Official test accuracy | Cost vs. dense | Accuracy retained |
| --- | ---: | ---: | ---: | ---: |
| Dense | 0 / 50,816 | 84.51% | 0.00 pp | 100.00% |
| Magnitude | 45,735 / 50,816 | 84.21% | 0.30 pp | 99.65% |
| Empirical Fisher | 45,735 / 50,816 | 83.87% | 0.64 pp | 99.24% |

Both pruning arms cleared the 90% budget and retained over 99% of the dense test accuracy. Magnitude scored 0.34 percentage points higher than Fisher on this seed. The [run summary](results/fashion_mnist/part3/summary.json) records exact counts and official test metrics.

## 5. Open or regenerate the charts

Each run folder pairs its raw per-epoch CSV with a PNG. Accuracy and loss use the training and validation splits. Part 3 charts add the share of weights that are exactly zero. Official test accuracy appears in the summary above.

| Run | Metrics | Chart |
| --- | --- | --- |
| Spiral | [CSV](results/spiral/learning_curve.csv) | [PNG](results/spiral/learning_curve.png) |
| Fashion-MNIST Part 2 | [CSV](results/fashion_mnist/dense_baseline/learning_curve.csv) | [PNG](results/fashion_mnist/dense_baseline/learning_curve.png) |
| Part 3 dense control | [CSV](results/fashion_mnist/part3/dense/learning_curve.csv) | [PNG](results/fashion_mnist/part3/dense/learning_curve.png) |
| Part 3 magnitude pruning | [CSV](results/fashion_mnist/part3/magnitude/learning_curve.csv) | [PNG](results/fashion_mnist/part3/magnitude/learning_curve.png) |
| Part 3 Fisher pruning | [CSV](results/fashion_mnist/part3/fisher/learning_curve.csv) | [PNG](results/fashion_mnist/part3/fisher/learning_curve.png) |

![Fisher pruning on Fashion-MNIST showing loss, accuracy, and the gradual rise to 90% sparsity](results/fashion_mnist/part3/fisher/learning_curve.png)

Training writes the CSVs. To redraw a chart after a run, pass the CSV to the Matplotlib plotting script. It writes the PNG beside the CSV.

```sh
python scripts/plot_learning_curve.py results/fashion_mnist/part3/fisher/learning_curve.csv \
  --title "Fashion-MNIST Part 3 - Fisher pruning"
```

## 6. Evidence 1 — Sparsity–accuracy Pareto curve

1. **Train at five budgets.** Run the sweep below. It trains one dense control at 0% and compares magnitude with empirical Fisher at 50%, 75%, 90%, and 95%. Every run uses the same Fashion-MNIST split, 784 → 64 → 10 MLP, seed 7, initial weights, mini-batch order, and 20 epochs. Pruned runs use the same cubic schedule after epochs 3–15, with five recovery epochs.
2. **Measure achieved sparsity and final accuracy.** Count exact zeros in the two stored weight matrices and divide by 50,816. Biases are excluded. Evaluate the epoch-20 model on the official 10,000-image test split.
3. **Plot and compare.** A measured point is on the frontier when no other measured point has at least as much sparsity and accuracy with one strictly higher. The green line connects those points. Its segments are visual guides between measured runs.

```sh
python -m sparseml.train.pareto --fashion-mnist-dir data/fashion_mnist
python scripts/plot_pareto.py results/fashion_mnist/pareto/sparsity_accuracy.csv
```

The second command uses Matplotlib from the pinned environment. [Raw sweep CSV](results/fashion_mnist/pareto/sparsity_accuracy.csv) and [Pareto chart](results/fashion_mnist/pareto/sparsity_accuracy.png).

| Target | Exact zeros | Achieved sparsity | Dense test accuracy | Magnitude test accuracy | Fisher test accuracy |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0% | 0 | 0.0000% | 84.51% | — | — |
| 50% | 25,408 | 50.0000% | — | 85.03% | 84.59% |
| 75% | 38,112 | 75.0000% | — | 84.69% | 84.39% |
| 90% | 45,735 | 90.0012% | — | 84.21% | 83.87% |
| 95% | 48,276 | 95.0016% | — | 82.70% | 83.33% |

![Fashion-MNIST test accuracy versus achieved sparsity, with the measured Pareto frontier highlighted](results/fashion_mnist/pareto/sparsity_accuracy.png)

On seed 7, magnitude gave the highest measured accuracy at 50%, 75%, and 90%. Fisher led at 95%, where it cost 1.18 percentage points relative to dense. At 90%, both methods retained over 99% of the dense test accuracy, with 5,081 nonzero weights left. These are single-seed measurements of accuracy and exact zeros. File size and inference latency require separate measurements.

## 7. Evidence 2 — Measure real inference cost

1. **Reproduce the 90% magnitude-pruned model.** Use the Fashion-MNIST split, seed, and schedule from the Pareto sweep. Evaluate two forward paths on the same weights, biases, ReLU, and inputs.
2. **Skip zeros during inference.** `SparseLinear` stores weights grouped by output neuron. It gathers only the input columns with stored nonzero weights, multiplies those pairs, and sums each group. An output with no nonzero weights receives only its bias. The dense comparison uses ordinary NumPy matrix multiplication on the same zero-filled arrays. That comparison still multiplies by zeros and earns no work reduction.
3. **Check outputs, then time inference.** Both paths agreed on all 10,000 test predictions at **84.21% accuracy**. Maximum absolute logit difference was **1.42e-14**. Timing uses `perf_counter_ns` on arm64 macOS with NumPy 2.5.5 and CPU thread limits set to one. Each path gets 50 warm-up calls and 15 timed repeats of 200 calls per batch size, with timing order alternating. Training, sparse conversion, and accuracy checks are outside the timing window.

| Measurement | Dense, zero-filled | Sparse, skips zeros |
| --- | ---: | ---: |
| Weight multiplications per image | 50,816 | 5,081 |
| Inference array payload | 407,120 bytes | 83,088 bytes |
| Median latency, batch of 1 | 5.49 µs | 19.77 µs |
| Median latency, batch of 128 | 62.96 µs | 1,060.29 µs |

The sparse path executes **90.0% fewer weight multiplications** and uses **79.6% fewer bytes of array payload**. Payload includes biases and the sparse index arrays and excludes Python object overhead and temporary arrays. The weight multiplication count comes from the dense matrix dimensions and the number of values actually multiplied by the sparse kernel. It excludes bias additions and ReLU, which both paths perform. The sparse path was **slower** for both measured batch sizes. Its gathers, intermediate products, and segmented sums add overhead that the optimized dense matrix multiplication avoids.

![Inference cost comparing dense and sparse arithmetic, array payload, and measured latency](results/fashion_mnist/inference_cost/cost.png)

[Raw cost CSV](results/fashion_mnist/inference_cost/cost.csv) and [individual timing samples](results/fashion_mnist/inference_cost/timing_samples.json).

```sh
OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python -m sparseml.train.benchmark_sparse \
  --fashion-mnist-dir data/fashion_mnist
python scripts/plot_inference_cost.py results/fashion_mnist/inference_cost/cost.csv
```

## 8. Evidence 3 — Compare Fisher with magnitude across seeds

The seed-7 curve suggested magnitude was better at 90% sparsity. To see whether that held beyond one run, we trained both methods on **ten fresh seeds (10–19)**. Within each pair, the data split, initial weights, batch order, learning rate, and schedule matched. Across pairs, the seed changes the split, initialization, and shuffle. Each model had **45,735 exact-zero weights out of 50,816**, and every model used the same official 10,000-image test split after training.

| Method | Mean test accuracy | Across-seed sample SD |
| --- | ---: | ---: |
| Magnitude | 84.396% | 0.204 pp |
| Empirical Fisher | 83.989% | 0.305 pp |

**Fisher trailed magnitude by 0.407 percentage points on average.** Magnitude won 9 of 10 pairs. The standard deviation of the paired differences was **0.380 pp**, so the gap varied substantially by seed. A paired bootstrap over seeds gave a **95% interval of −0.642 to −0.192 pp** for Fisher minus magnitude. An exact two-sided sign-flip test gave **p = 0.0078** under a zero-effect, sign-symmetric null. Both checks point to a disadvantage for Fisher under this protocol. The uncertainty describes variation across runs on this benchmark, conditional on the shared test set and fixed training choices.

![Per-seed Fisher minus magnitude test accuracy, with the mean and paired 95% bootstrap interval](results/fashion_mnist/baseline_comparison/paired_accuracy.png)

[Raw per-seed CSV](results/fashion_mnist/baseline_comparison/paired_accuracy.csv) · [Statistical summary and settings](results/fashion_mnist/baseline_comparison/summary.json)

## 9. Evidence 4 — Test one falsifiable claim

**Claim.** At 90% Fashion-MNIST weight sparsity, empirical-Fisher pruning improves mean official test accuracy over magnitude pruning by **less than 0.50 percentage points** under this training protocol.

We recorded the claim and decision rule before running seeds 10–19. A gain of 0.50 points means 50 additional correct predictions on the official test split. The decision rule requires the **one-sided 95% paired bootstrap upper bound** to fall below +0.50 pp. The measured upper bound was **−0.224 pp**, so this run supports the claim. A future matched experiment can challenge it by measuring a reliably larger gain. [Claim and decision rule](results/fashion_mnist/baseline_comparison/claim.md)

```sh
OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python -m sparseml.train.compare_seeds \
  --fashion-mnist-dir data/fashion_mnist
python scripts/plot_paired_pruning.py results/fashion_mnist/baseline_comparison/paired_accuracy.csv
```

## 10. Diagnostic — Does the score predict a single removal?

Train seed 7 for three dense epochs, the warm-up used before the first Part 3 cut. Estimate Fisher scores on 512 training examples. Choose 128 weights from each linear layer using seed 27. For each candidate, remove only that weight, measure the change in mean cross-entropy on all 2,000 validation examples, and restore the checkpoint before the next candidate. The official test set is outside this diagnostic.

| Candidates | Magnitude Spearman | Fisher Spearman |
| --- | ---: | ---: |
| Hidden layer (128) | 0.153 | 0.013 |
| Output layer (128) | 0.202 | 0.314 |
| Pooled, equal count per layer (256) | 0.245 | 0.261 |

Spearman measures agreement in ranking, from −1 to +1, with tied values receiving average ranks. Fisher's pooled edge was **0.016**, and the direction changed between layers. The pooled sample gives both layers equal representation even though the hidden matrix is much larger. This is a single-checkpoint diagnostic with no retraining between probes. It shows how scores rank these individual removals. The matched ten-seed run remains the evidence for removing many weights and then retraining.

![Rank correlation between pruning scores and measured individual removal losses](results/fashion_mnist/score_fidelity/single_removals.png)

[Raw single-removal measurements](results/fashion_mnist/score_fidelity/single_removals.csv) · [Summary](results/fashion_mnist/score_fidelity/summary.json)

```sh
OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python -m sparseml.train.fidelity \
  --fashion-mnist-dir data/fashion_mnist
python scripts/plot_score_fidelity.py results/fashion_mnist/score_fidelity/summary.json
```
