import numpy as np

def infer_operator(X_hat, dX_hat):
    """
    Learn the reduced operator A_hat using least squares.
    """

    # Remove the last snapshot so dimensions match
    D = X_hat[:-1]

    # Solve D @ A_hat.T ≈ dX_hat
    A_hat_T, _, _, _ = np.linalg.lstsq(D, dX_hat, rcond=None)

    A_hat = A_hat_T.T

    return A_hat
def simulate_reduced(A_hat, x0_hat, dt, steps):
    """
    Simulate the reduced-order model using Forward Euler.
    """

    r = len(x0_hat)

    X_hat_sim = np.zeros((steps, r))
    X_hat_sim[0] = x0_hat

    for k in range(steps - 1):
        X_hat_sim[k + 1] = X_hat_sim[k] + dt * (A_hat @ X_hat_sim[k])

    return X_hat_sim