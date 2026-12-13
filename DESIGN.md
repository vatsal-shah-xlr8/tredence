# Design of the self-pruning network

## 1. Why the importance score estimates removal cost

Let `w_i` be one active weight and `L(w)` the mean cross-entropy. Removing the connection changes just that coordinate by `−w_i`. With the other weights fixed, a second-order Taylor expansion gives

```text
L(w − w_i e_i) − L(w) ≈ −g_i w_i + ½ H_ii w_i²
```

Here `g_i` is the mean loss gradient and `H_ii` is the diagonal curvature for that weight. Near a stationary point, the mean gradient is small. We drop the first term and use the empirical Fisher diagonal `F_ii = mean_n[(∂ℓ_n/∂w_i)²]` as a nonnegative curvature proxy. The removal score is **`½ w_i² F_ii`**. Magnitude only knows how far a weight is from zero. Fisher also asks how strongly individual examples respond to that weight.

For a linear layer with input `X` and output `z = XW + b`, the per-example gradient for `W_ij` is `X_ni × D_nj`, where `D_nj = ∂ℓ_n/∂z_nj`. For a batch of size `B`, the engine returns `z.grad = D/B` because its loss is averaged. Recover `D = B × z.grad` before squaring, then compute

```text
F = (X²)ᵀ @ (D²) / B
```

The squares are element-wise. Combining batches by their example counts handles a shorter last batch. Squaring a batch-average gradient would erase sensitivity when per-example gradients cancel. The tests compare the matrix formula against separate backward passes and include a zero-mean, nonzero-second-moment case. [Implementation](sparseml/prune/criteria.py) · [Tests](tests/test_part3.py)

The empirical Fisher is a proxy rather than an exact Hessian. The Taylor estimate is local, and removing many weights together can introduce interactions and change which ReLUs are active. The cubic schedule reduces the size of late cuts and gives surviving weights time to readjust. Across ten matched seeds at 90% sparsity, Fisher trailed magnitude by **0.407 percentage points** on average. We keep both methods because the matched evidence matters more than the score's complexity. [Paired results](results/fashion_mnist/baseline_comparison/summary.json)

## 2. What gradient a masked weight receives

The model uses the effective weight `θ_i = m_i w_i`, with `m_i` fixed during that forward and backward pass. The chain rule gives **`∂L/∂w_i = m_i × ∂L/∂θ_i`**. A masked weight therefore contributes an exact zero in forward and receives an exact zero gradient in backward. With the mask held fixed, nudging the stored weight cannot change the prediction. That is the function we differentiate and verify by finite differences.

Changing a mask creates a new parameter leaf. An older graph retains the forward value and mask it captured, so its gradients reach its own leaf. The optimizer updates only the current active coordinates. Adam clears both moments and the per-coordinate step count before updating a weight whose mask changed. A revived weight starts at zero and receives the same first update as a fresh Adam coordinate given the same gradient, using `t = 1` for bias correction. The mask itself is a discrete pruning decision made between steps. Automatic regrowth would need a separate signal to score inactive connections. [Parameter masks](sparseml/engine/parameter.py) · [Optimizer](sparseml/nn/optim.py) · [Mask tests](tests/test_pruning.py)

## 3. Where the engine bottlenecks

I profiled 300 training updates of the dense **784 → 64 → 10** Fashion-MNIST MLP on arm64 macOS with Python 3.14.10, NumPy 2.5.5, and one BLAS thread. The probe used 120-example batches from the training subset and excluded data loading and evaluation. These are inclusive `cProfile` times for this probe.

| Profiled region | Time |
| --- | ---: |
| Whole training probe | 645 ms |
| Adam step | 478 ms |
| Tensor backward | 75 ms |
| Matrix multiply backward rules, included in Tensor backward | 35 ms |
| Whole model forward | 49 ms |

Adam dominated this workload. Within the engine, matrix multiply backward rules were the largest measured component. For example, the first layer computes a gradient with respect to constant input pixels even though the engine later discards it. The engine also stores an immutable array for every result and copies retained gradients. This is straightforward to reason about, but allocation and graph bookkeeping can become more visible as a workload adds many small operations.

I would first skip matrix gradient branches for parents with `requires_grad=False` and give Adam a fast path for fully active tensors without coordinate changes. I would then profile allocations before reusing temporary buffers or fusing linear, bias, and activation operations. Keep saved forward arrays immutable and preserve gradient accumulation for shared branches, repeated calls to backward, and calibration gradients. Validate changes with the finite-difference and masking suites and with a matched before-and-after profile. [Engine](sparseml/engine/autodiff.py) · [Adam](sparseml/nn/optim.py)

## 4. How I would serve a pruned model in a multi-tenant service

1. **Export immutable model versions.** Train and prune offline. Export weights, sparse indices, biases, input normalization, and class labels as a versioned artifact with a checksum. Record expected shapes, dtype, achieved sparsity, and quality metrics. Inference needs forward weights only. Keep a verified dense artifact available for fallback.
2. **Select a kernel using measurements.** Validate prediction parity against the dense reference before rollout. Benchmark end-to-end p50, p95, and p99 latency, throughput, and peak memory at realistic batch sizes on the serving hardware. The current NumPy sparse kernel reduces weight multiplications and array payload but is slower than dense NumPy. I would keep dense serving for this model until a native sparse or block-sparse kernel meets the latency and quality targets. If artifacts are small but dense runtime is faster, a worker can load compressed weights and expand them once into a cached dense representation, subject to its memory budget. [Current benchmark](results/fashion_mnist/inference_cost/cost.csv)
3. **Isolate tenants and bound resources.** Authorize requests against the tenant's model version. Apply per-tenant rate, concurrency, queue, and batch-size limits. Batch only requests with compatible model versions, shapes, and isolation policies, and cap queue delay against the latency target. Partition caches by authorized model version, cap resident memory, and give high-isolation tenants dedicated workers when required. Keep customer inputs out of shared logs and persistent caches.
4. **Roll out and monitor by model version.** Canary the new version, track errors, tail latency, queue depth, memory, and accuracy on labeled evaluation traffic, and compare against the current model. Roll back by switching the routed artifact version. Continue pruning and any regrowth offline so in-flight requests always see a consistent model.
