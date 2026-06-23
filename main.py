import numpy as np
from operator_inference import infer_operator, simulate_reduced
from heat import X, dt, steps
from pod import compute_pod

# Number of POD modes
r = 8

# Compute POD basis
V = compute_pod(X, r)

print("POD Basis Shape:", V.shape)

# Project snapshots
X_hat = X @ V

print("Projected Snapshot Shape:", X_hat.shape)
# Compute reduced derivatives
dX_hat = (X_hat[1:] - X_hat[:-1]) / dt

print("Derivative Shape:", dX_hat.shape)
# Learn reduced operator
A_hat = infer_operator(X_hat, dX_hat)

print("Reduced Operator Shape:", A_hat.shape)
# Initial reduced state
x0_hat = X_hat[0]

# Simulate the reduced model
X_hat_sim = simulate_reduced(A_hat, x0_hat, dt, steps)

print("Simulated Reduced Shape:", X_hat_sim.shape)
# Reconstruct full-order solution
X_reconstructed = X_hat_sim @ V.T

print("Reconstructed Shape:", X_reconstructed.shape)
# Compute relative reconstruction error
error = np.linalg.norm(X - X_reconstructed) / np.linalg.norm(X)

print(f"Relative Error: {error:.6e}")
import matplotlib.pyplot as plt

plt.figure(figsize=(8,5))

plt.plot(X[500], label="Full Order Model", linewidth=2)
plt.plot(X_reconstructed[500], "--", label="Reduced Order Model", linewidth=2)

plt.xlabel("Grid Point")
plt.ylabel("Temperature")
plt.title("Operator Inference: Full vs Reduced Model")

plt.legend()
plt.grid(True)

plt.savefig("comparison.png")

print("Comparison plot saved!")