# Self-pruning neural network

A NumPy neural network that learns to classify Fashion-MNIST images and gradually removes its least-important connections. At **90% sparsity**, the seed-7 magnitude run kept **84.21% test accuracy** versus **84.51%** for the dense model. The sparse inference path skipped **90% of weight multiplications** and used **79.6% fewer bytes of array payload**. It ran slower than dense NumPy at the measured batch sizes.

## Install and prepare the data

Run from the repository root. The verified environment is Python **3.14.10**, NumPy **2.5.5**, and Matplotlib **3.11.2**.

```sh
python3.14 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/download_fashion_mnist.py
```

The download command fetches the four official Fashion-MNIST files into `data/fashion_mnist/` and verifies their SHA-256 hashes. For an offline run, use an existing dataset directory and pass it with `--fashion-mnist-dir`. The training and inference code uses NumPy and the Python standard library. Scikit-learn is permitted only for loading a standard dataset and is unused here. Matplotlib is used for plots.

## Reproduction commands

| Task | Command |
| --- | --- |
| Part 1 finite-difference gradient checks | `python -m unittest discover -s tests -p 'test_autodiff.py' -v` |
| Part 1 masked-weight and revival checks | `python -m unittest discover -s tests -p 'test_pruning.py' -v` |
| Part 2 Fashion-MNIST training | `python -m sparseml.train.fashion_mnist --fashion-mnist-dir data/fashion_mnist` |
| Part 3 gradual self-pruning | `python -m sparseml.train.pruned_fashion_mnist --fashion-mnist-dir data/fashion_mnist` |
| Part 4 Pareto sweep and plot | `python -m sparseml.train.pareto --fashion-mnist-dir data/fashion_mnist && python scripts/plot_pareto.py results/fashion_mnist/pareto/sparsity_accuracy.csv` |
| All tests | `python -m unittest discover -s tests -v` |
| All experiments and charts | `sh scripts/reproduce.sh` |

`python -m sparseml.train` runs the synthetic spiral baseline. The full reproduction script verifies data, fixes CPU thread limits, and writes fresh outputs under `results/reproduced/`. The baseline and sweep use seed 7. The paired comparison uses seeds 10–19 and bootstrap seed 2026. Expect wall-clock measurements to vary by machine.

## Part 4 evidence

| Evidence | Results |
| --- | --- |
| Sparsity–accuracy Pareto curve | [Plot](results/fashion_mnist/pareto/sparsity_accuracy.png) · [Raw CSV](results/fashion_mnist/pareto/sparsity_accuracy.csv) |
| Real sparse inference cost | [Plot](results/fashion_mnist/inference_cost/cost.png) · [Raw CSV](results/fashion_mnist/inference_cost/cost.csv) · [Timing samples](results/fashion_mnist/inference_cost/timing_samples.json) |
| Fisher vs. magnitude at matched sparsity | [Plot](results/fashion_mnist/baseline_comparison/paired_accuracy.png) · [Raw CSV](results/fashion_mnist/baseline_comparison/paired_accuracy.csv) · [Statistics](results/fashion_mnist/baseline_comparison/summary.json) |
| Falsifiable claim | [Claim and decision rule](results/fashion_mnist/baseline_comparison/claim.md) |

![Fashion-MNIST test accuracy versus measured sparsity](results/fashion_mnist/pareto/sparsity_accuracy.png)

At 90% sparsity across ten paired seeds, Fisher averaged **83.989%** and magnitude averaged **84.396%** test accuracy. The 95% paired bootstrap interval for Fisher minus magnitude was **−0.642 to −0.192 percentage points**. The result supports the stated claim that Fisher's mean gain under this protocol is less than 0.50 points.

## Project layout

| Directory | Contents |
| --- | --- |
| [sparseml/engine/](sparseml/engine/) | Tensor operations, reverse-mode autodiff, and mask-aware parameters |
| [sparseml/nn/](sparseml/nn/) | Layers, optimizers, and sparse inference |
| [sparseml/prune/](sparseml/prune/) | Fisher scoring, pruning schedules, and exact weight budgets |
| [sparseml/train/](sparseml/train/) | Dataset loaders, training loop, experiment commands, and benchmarks |
| [tests/](tests/) | Gradient checks, masking, optimizer revival, training, and sparse inference tests |
| [scripts/](scripts/) | Dataset verification, chart generation, and end-to-end reproduction |
| [results/](results/README.md) | Raw results, figures, and evidence index |

[Design answers](DESIGN.md) · [Detailed experiment walkthrough](README_EXPERIMENTS.md)
