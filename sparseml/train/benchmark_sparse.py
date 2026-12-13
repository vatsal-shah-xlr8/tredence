"""Measure arithmetic work, array storage, and inference latency on Fashion-MNIST."""

import csv
import json
import os
import platform
import time

import numpy as np

from ..nn.layers import Linear
from ..nn.sparse_inference import SparseLinear
from .pruned_fashion_mnist import train_run, training_parser, validate_schedule
from .reporting import draw_chart


def measure_latency(paths, examples, warmup, repeats, calls):
    for _ in range(warmup):
        for forward in paths.values():
            forward(examples)

    samples = {name: [] for name in paths}
    entries = tuple(paths.items())
    for repetition in range(repeats):
        order = entries if repetition % 2 == 0 else reversed(entries)
        for name, forward in order:
            start = time.perf_counter_ns()
            for _ in range(calls):
                forward(examples)
            elapsed = time.perf_counter_ns() - start
            samples[name].append(elapsed / calls / 1000)
    return samples


def main():
    parser = training_parser(__doc__, "results/fashion_mnist/inference_cost")
    parser.add_argument("--repeats", type=int, default=15)
    parser.add_argument("--calls", type=int, default=200)
    args = parser.parse_args()
    validate_schedule(parser, args)
    if min(args.repeats, args.calls) < 1:
        parser.error("Use positive repeats and calls.")

    # Reproduce the 90%-pruned magnitude point on the measured frontier.
    model, (features, labels), _ = train_run("magnitude", args, 0.90)
    first, last = [layer for layer in model.layers if isinstance(layer, Linear)]
    w1, b1 = first.weight.data, first.bias.data
    w2, b2 = last.weight.data, last.bias.data
    sparse_first, sparse_last = SparseLinear(w1, b1), SparseLinear(w2, b2)

    def dense_forward(x):
        return np.maximum(x @ w1 + b1, 0) @ w2 + b2

    def sparse_forward(x):
        return sparse_last(np.maximum(sparse_first(x), 0))

    max_error = 0.0
    correct = 0
    for start in range(0, len(labels), 128):
        batch = features[start:start + 128]
        expected, actual = dense_forward(batch), sparse_forward(batch)
        np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-10)
        np.testing.assert_array_equal(actual.argmax(axis=1), expected.argmax(axis=1))
        max_error = max(max_error, float(np.max(np.abs(actual - expected))))
        correct += int(np.count_nonzero(actual.argmax(axis=1) == labels[start:start + 128]))

    weights = w1.size + w2.size
    nonzero = sparse_first.values.size + sparse_last.values.size
    np.testing.assert_equal(weights - nonzero, int(np.ceil(0.90 * weights)))
    biases = b1.size + b2.size
    paths = {"dense_zero_filled": dense_forward, "sparse": sparse_forward}
    multiplications = {"dense_zero_filled": weights, "sparse": nonzero}
    payloads = {
        "dense_zero_filled": sum(array.nbytes for array in (w1, b1, w2, b2)),
        "sparse": sparse_first.payload_bytes + sparse_last.payload_bytes,
    }
    rows, timings = [], {}
    for batch_size in (1, 128):
        samples = measure_latency(paths, features[:batch_size], 50, args.repeats, args.calls)
        timings[str(batch_size)] = samples
        for name, latencies in samples.items():
            rows.append({
                "path": name,
                "batch_size": batch_size,
                "weight_multiplications_per_image": multiplications[name],
                "nonzero_weights": nonzero,
                "biases": biases,
                "array_payload_bytes": payloads[name],
                "median_microseconds_per_batch": float(np.median(latencies)),
                "p10_microseconds_per_batch": float(np.percentile(latencies, 10)),
                "p90_microseconds_per_batch": float(np.percentile(latencies, 90)),
                "test_accuracy": correct / len(labels),
            })

    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "cost.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    metadata = {
        "platform": platform.platform(), "python": platform.python_version(),
        "numpy": np.__version__, "seed": args.seed, "epochs": args.epochs,
        "training_batch_size": args.batch_size, "learning_rate": args.learning_rate,
        "first_prune_epoch": args.first_prune, "last_prune_epoch": args.last_prune,
        "warmup_calls_per_path": 50, "repeats": args.repeats, "calls_per_repeat": args.calls,
        "thread_settings": {key: os.environ.get(key) for key in
                            ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")},
        "max_logit_error": max_error,
        "timing_samples_microseconds_per_batch": timings,
    }
    (args.output_dir / "timing_samples.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Test accuracy {correct / len(labels):.2%}, max logit error {max_error:.2e}")
    print(f"Wrote inference cost evidence to {args.output_dir}", flush=True)
    draw_chart("inference_cost", args.output_dir / "cost.csv")


if __name__ == "__main__":
    main()
