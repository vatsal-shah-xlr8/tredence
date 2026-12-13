# Self-pruning neural network

A NumPy project that builds an autodiff engine, trains a small classifier, and measures how much accuracy it keeps when 90% of its weights are pruned.

## 1. Set up the project and verify the autodiff engine

Training uses NumPy and the Python standard library. The assignment allows scikit-learn only to load a standard dataset. This project loads data directly. Run these commands from the repository root.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

### Autodiff

`Tensor` stores a read-only value, parent tensors, and a function that propagates an incoming gradient to its parents. `backward()` traverses the graph in reverse topological order and adds every gradient contribution to shared parents. It sums across axes that NumPy broadcast during the forward pass. Each call computes fresh contributions and accumulates them in `.grad`. A non-scalar output takes an explicit seed of the same shape. ReLU uses a derivative of zero at the origin.

`softmax_cross_entropy` takes a batch of logits and integer class IDs. It subtracts the maximum logit from each row before exponentiating and computes the loss in log space.

### Masking and momentum

A parameter's trainable leaf is used through `parameter.tensor()`. A false mask entry gives an effective value of zero and a zero derivative with respect to the underlying weight. Use `parameter.set_mask(...)` to choose which connections are active.

Change masks between training steps. Each mask change or optimizer update creates a fresh leaf. Existing graphs keep their forward values and can backpropagate into their own leaves. Revival starts the weight at zero and clears its momentum before the next update. Momentum SGD tracks per-coordinate mask changes, including prune-and-revive cycles that happen between optimizer steps.

## 2. Train the default spiral model

Run the default spiral baseline from the repository root. Both dataset entry points share the training loop in `sparseml/training.py`.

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
python -m sparseml.train_fashion_mnist --fashion-mnist-dir /path/to/fashion-mnist
```

The run used the four files in the local `aqua-self-pruning-network` reference project. Their SHA-256 hashes matched that project's dataset manifest. The loader flattens the pixels and scales them to [0, 1]. Seed 7 selects 12,000 training and 2,000 disjoint validation images from the official training split. The 784 → 64 → 10 MLP uses a ReLU hidden layer, Adam at 0.001, batches of up to 128, and 20 epochs. The official 10,000-image test split is evaluated after training.

| Split | Final loss | Final accuracy |
| --- | ---: | ---: |
| Training | 0.2916 | 89.66% |
| Validation | 0.3867 | 86.20% |
| Official test | 0.4347 | 84.51% |

Training completed all 1,880 updates with finite values. [Per-epoch metrics](results/fashion_mnist/learning_curve.csv) and [learning curve plot](results/fashion_mnist/learning_curve.png).

## 4. Compare pruning methods on Fashion-MNIST

```sh
python -m sparseml.train_pruned_fashion_mnist --fashion-mnist-dir /path/to/fashion-mnist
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
| Fashion-MNIST Part 2 | [CSV](results/fashion_mnist/learning_curve.csv) | [PNG](results/fashion_mnist/learning_curve.png) |
| Part 3 dense control | [CSV](results/fashion_mnist/part3/dense/learning_curve.csv) | [PNG](results/fashion_mnist/part3/dense/learning_curve.png) |
| Part 3 magnitude pruning | [CSV](results/fashion_mnist/part3/magnitude/learning_curve.csv) | [PNG](results/fashion_mnist/part3/magnitude/learning_curve.png) |
| Part 3 Fisher pruning | [CSV](results/fashion_mnist/part3/fisher/learning_curve.csv) | [PNG](results/fashion_mnist/part3/fisher/learning_curve.png) |

![Fisher pruning on Fashion-MNIST showing loss, accuracy, and the gradual rise to 90% sparsity](results/fashion_mnist/part3/fisher/learning_curve.png)

Training writes the CSVs. To redraw a chart after a run, install Pillow and pass the CSV to the plotting script. It writes the PNG beside the CSV.

```sh
python -m pip install "Pillow>=10.1"
python scripts/plot_learning_curve.py results/fashion_mnist/part3/fisher/learning_curve.csv \
  --title "Fashion-MNIST Part 3 - Fisher pruning"
```
