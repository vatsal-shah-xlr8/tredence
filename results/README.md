# Experiment results

Run `sh scripts/plot_results.sh` from the repository root to redraw the charts from these results. See the [Part 3 summary](fashion_mnist/part3/summary.json) for the final comparison.

| Experiment | Raw data | Chart | What it measures |
| --- | --- | --- | --- |
| Spiral baseline | [CSV](spiral/learning_curve.csv) | [Chart](spiral/learning_curve.png) | Part 2 learning on synthetic data |
| Fashion-MNIST dense baseline | [CSV](fashion_mnist/dense_baseline/learning_curve.csv) | [Chart](fashion_mnist/dense_baseline/learning_curve.png) | Part 2 learning on clothing images |
| Part 3 dense control | [CSV](fashion_mnist/part3/dense/learning_curve.csv) | [Chart](fashion_mnist/part3/dense/learning_curve.png) | Training without pruning |
| Part 3 magnitude | [CSV](fashion_mnist/part3/magnitude/learning_curve.csv) | [Chart](fashion_mnist/part3/magnitude/learning_curve.png) | Training and sparsity for magnitude pruning |
| Part 3 Fisher | [CSV](fashion_mnist/part3/fisher/learning_curve.csv) | [Chart](fashion_mnist/part3/fisher/learning_curve.png) | Training and sparsity for Fisher pruning |
| Sparsity sweep | [CSV](fashion_mnist/pareto/sparsity_accuracy.csv) | [Chart](fashion_mnist/pareto/sparsity_accuracy.png) | Test accuracy across five budgets |
| Inference cost | [CSV](fashion_mnist/inference_cost/cost.csv), [timings](fashion_mnist/inference_cost/timing_samples.json) | [Chart](fashion_mnist/inference_cost/cost.png) | Work, array payload, and latency |
| Paired seed comparison | [CSV](fashion_mnist/baseline_comparison/paired_accuracy.csv), [summary](fashion_mnist/baseline_comparison/summary.json) | [Chart](fashion_mnist/baseline_comparison/paired_accuracy.png) | Variation across ten matched seeds |
| Single-weight score fidelity | [CSV](fashion_mnist/score_fidelity/single_removals.csv) · [Summary](fashion_mnist/score_fidelity/summary.json) | [Chart](fashion_mnist/score_fidelity/single_removals.png) | Ranking agreement with measured loss changes |

The [claim and decision rule](fashion_mnist/baseline_comparison/claim.md) explain how to interpret the paired comparison. The [main README](../README.md) shows how to reproduce each result.
