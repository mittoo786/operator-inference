import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import solve

# -----------------------------
# Parameters
# -----------------------------
N = 127                  # Interior grid points
T = 1.0                  # Final time
dt = 0.001               # Time step
mu = 1.0                 # Thermal diffusivity

steps = int(T / dt)

# -----------------------------
# Spatial grid
# -----------------------------
x = np.linspace(0, 1, N + 2)
dx = x[1] - x[0]
x_interior = x[1:-1]

# -----------------------------
# Initial condition
# -----------------------------
u = np.zeros(N)

# Boundary conditions
left_bc = 1.0
right_bc = 1.0

# -----------------------------
# Finite Difference Laplacian
# -----------------------------
A = np.zeros((N, N))

for i in range(N):
    A[i, i] = -2.0

    if i > 0:
        A[i, i - 1] = 1.0

    if i < N - 1:
        A[i, i + 1] = 1.0

A = (mu / dx**2) * A

# -----------------------------
# Implicit Euler Matrix
# -----------------------------
I = np.eye(N)
M = I - dt * A

# -----------------------------
# Solve Heat Equation
# -----------------------------
X = np.zeros((steps, N))

for n in range(steps):

    b = u.copy()

    # Boundary contributions
    b[0] += dt * mu * left_bc / dx**2
    b[-1] += dt * mu * right_bc / dx**2

    u = solve(M, b)

    X[n] = u


# -------------------------------------------------
# Run this part ONLY when heat.py is executed directly
# -------------------------------------------------
if __name__ == "__main__":

    print("Simulation complete!")
    print(X.shape)
    print(X[-1][:10])

    plt.figure(figsize=(8,5))

    plt.plot(x_interior, X[0], label="Initial")
    plt.plot(x_interior, X[-1], label="Final")

    plt.xlabel("Position")
    plt.ylabel("Temperature")
    plt.title("1D Heat Equation")
    plt.legend()

    plt.savefig("heat_result.png")

    print("Plot saved!")