# Claim and decision rule

**Claim.** At 90% Fashion-MNIST weight sparsity, the empirical-Fisher pruning rule improves mean official test accuracy over magnitude pruning by **less than 0.50 percentage points** under the Part 3 training protocol.

The exploratory seed-7 sweep suggested that Fisher did not have a clear advantage at 90%. Before starting this comparison we set aside seeds 10–19 and chose +0.50 percentage points as the smallest gain we would call material. On the 10,000-image test set this margin corresponds to 50 additional correct predictions. Seed 7 is excluded from the analysis.

Pair the methods within each seed. Compute Fisher accuracy minus magnitude accuracy in percentage points, then resample the ten seed pairs 50,000 times with replacement. Support the claim only if the 95th percentile of the bootstrap mean difference is below +0.50 points. Otherwise this run does not support it. Also report a two-sided 95% paired bootstrap interval and an exact two-sided sign-flip test for a zero paired difference, assuming sign symmetry under the null.

This is a one-sided bound on Fisher's gain. It does not establish equivalence, and it applies to this model, dataset split procedure, shared test set, and training schedule.
