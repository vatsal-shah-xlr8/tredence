# tredence

Reverse Auto diff self pruning neural network

## NumPy autodiff with parameter masking

This project implements Part 1 using NumPy and the Python standard library. Scikit-learn may be used only to load a standard dataset. It is not used here. The tests use small arrays to isolate derivative and optimizer behavior.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

## Autodiff

`Tensor` stores a read-only value, parent tensors, and a function that propagates an incoming gradient to its parents. `backward()` traverses the graph in reverse topological order and adds every gradient contribution to shared parents. It sums across axes that NumPy broadcast during the forward pass. Each call computes fresh contributions and accumulates them in `.grad`. A non-scalar output takes an explicit seed of the same shape. ReLU uses a derivative of zero at the origin.

`softmax_cross_entropy` takes a batch of logits and integer class IDs. It subtracts the maximum logit from each row before exponentiating and computes the loss in log space.

## Masking and momentum

A parameter's trainable leaf is used through `parameter.tensor()`. A false mask entry gives an effective value of zero and a zero derivative with respect to the underlying weight. Use `parameter.set_mask(...)` to choose which connections are active.

Change masks between training steps. Each mask change or optimizer update creates a fresh leaf. Existing graphs keep their forward values and can backpropagate into their own leaves. Revival starts the weight at zero and clears its momentum before the next update. Momentum SGD tracks per-coordinate mask changes, including prune-and-revive cycles that happen between optimizer steps.

## Part 2 training baseline

Run the default spiral baseline from the repository root. Both dataset entry points share the training loop in `sparseml/training.py`.

```sh
python -m sparseml.train
python -m unittest discover -s tests -v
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

### Fashion-MNIST baseline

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
