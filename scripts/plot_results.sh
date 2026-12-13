#!/bin/sh
# Redraw charts for existing CSVs without retraining.
set -eu

output=${1:-results}
python_cmd=${PYTHON:-python}
export MPLCONFIGDIR="${MPLCONFIGDIR:-.mplconfig}"

if [ ! -d "$output" ]; then
    printf 'Results directory not found: %s\n' "$output" >&2
    exit 1
fi

draw() {
    if [ -f "$2" ]; then
        "$python_cmd" "$@"
    fi
}

draw scripts/plot_learning_curve.py "$output/spiral/learning_curve.csv" --title "Spiral classification"
draw scripts/plot_learning_curve.py "$output/fashion_mnist/dense_baseline/learning_curve.csv" \
    --title "Fashion-MNIST dense baseline"
for method in dense magnitude fisher; do
    draw scripts/plot_learning_curve.py "$output/fashion_mnist/part3/$method/learning_curve.csv" \
        --title "Fashion-MNIST Part 3: $method"
done
draw scripts/plot_pareto.py "$output/fashion_mnist/pareto/sparsity_accuracy.csv"
draw scripts/plot_inference_cost.py "$output/fashion_mnist/inference_cost/cost.csv"
draw scripts/plot_paired_pruning.py "$output/fashion_mnist/baseline_comparison/paired_accuracy.csv"
draw scripts/plot_score_fidelity.py "$output/fashion_mnist/score_fidelity/summary.json"
