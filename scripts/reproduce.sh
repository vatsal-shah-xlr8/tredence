#!/bin/sh
# Run from the repository root with the pinned environment active.
set -eu

dataset=${1:-data/fashion_mnist}
output=${2:-results/reproduced}
python_cmd=${PYTHON:-python}

export OPENBLAS_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export MPLCONFIGDIR="${MPLCONFIGDIR:-.mplconfig}"
export PYTHONUNBUFFERED=1

"$python_cmd" scripts/download_fashion_mnist.py --output-dir "$dataset"
"$python_cmd" -m unittest discover -s tests -v
"$python_cmd" -m sparseml.train --output "$output/spiral/learning_curve.csv"
"$python_cmd" -m sparseml.train.fashion_mnist --fashion-mnist-dir "$dataset" \
    --output "$output/fashion_mnist/dense_baseline/learning_curve.csv"
"$python_cmd" -m sparseml.train.pruned_fashion_mnist --fashion-mnist-dir "$dataset" \
    --output-dir "$output/fashion_mnist/part3"
"$python_cmd" -m sparseml.train.pareto --fashion-mnist-dir "$dataset" \
    --output-dir "$output/fashion_mnist/pareto"
"$python_cmd" -m sparseml.train.benchmark_sparse --fashion-mnist-dir "$dataset" \
    --output-dir "$output/fashion_mnist/inference_cost"
"$python_cmd" -m sparseml.train.compare_seeds --fashion-mnist-dir "$dataset" \
    --output-dir "$output/fashion_mnist/baseline_comparison"
"$python_cmd" -m sparseml.train.fidelity --fashion-mnist-dir "$dataset" \
    --output-dir "$output/fashion_mnist/score_fidelity"

"$python_cmd" scripts/plot_learning_curve.py "$output/spiral/learning_curve.csv" --title "Spiral classification"
"$python_cmd" scripts/plot_learning_curve.py "$output/fashion_mnist/dense_baseline/learning_curve.csv" \
    --title "Fashion-MNIST dense baseline"
for method in dense magnitude fisher; do
    "$python_cmd" scripts/plot_learning_curve.py "$output/fashion_mnist/part3/$method/learning_curve.csv" \
        --title "Fashion-MNIST Part 3: $method"
done
"$python_cmd" scripts/plot_pareto.py "$output/fashion_mnist/pareto/sparsity_accuracy.csv"
"$python_cmd" scripts/plot_inference_cost.py "$output/fashion_mnist/inference_cost/cost.csv"
"$python_cmd" scripts/plot_paired_pruning.py "$output/fashion_mnist/baseline_comparison/paired_accuracy.csv"
"$python_cmd" scripts/plot_score_fidelity.py "$output/fashion_mnist/score_fidelity/summary.json"
