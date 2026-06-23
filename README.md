# Operator Inference for the Heat Equation

## Workflow

1. Solve the full-order heat equation using the finite difference method and implicit Euler.
2. Store solution snapshots over time.
3. Compute a POD basis using Singular Value Decomposition (SVD).
4. Project the snapshots onto the reduced POD basis.
5. Estimate time derivatives using finite differences.
6. Infer the reduced operator using least-squares regression.
7. Simulate the reduced-order model.
8. Reconstruct the full-order solution.
9. Compare the reconstructed solution with the original solution using the relative error.