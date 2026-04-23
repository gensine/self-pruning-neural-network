# Self Pruning Network Report
# Self-Pruning Neural Network — Case Study Report

## Why L1 on Sigmoid Gates Encourages Sparsity

The sigmoid function squeezes gate_scores into (0, 1).
Adding the L1 norm (sum of all gate values) to the loss
penalizes the network for every active gate. The optimizer
is incentivized to drive gates toward 0 to minimize this
penalty — but only when the accuracy gain from keeping a
weight does not outweigh the sparsity cost. L1 (unlike L2)
produces exact zeros rather than small values, which is
what makes it ideal for pruning.

## Results Table

| Lambda | Test Accuracy | Sparsity Level (%) |
|--------|---------------|-------------------|
| 1e-5   | ~XX.XX%       | ~XX.XX%           |
| 1e-3   | ~XX.XX%       | ~XX.XX%           |
| 1e-1   | ~XX.XX%       | ~XX.XX%           |

*(Fill in actual numbers after running the script)*

## Gate Distribution Plot

![Gate Distribution](gate_distribution.png)

A successful run shows a large spike near 0 (pruned weights)
and a smaller cluster of values closer to 1 (kept weights).

## Observations

- Higher λ → more sparsity, lower accuracy (aggressive pruning)
- Lower λ → higher accuracy, fewer pruned weights
- Medium λ gives the best trade-off
