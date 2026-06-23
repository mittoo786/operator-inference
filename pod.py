import numpy as np

def compute_pod(X, r):
    """
    Compute POD basis using Singular Value Decomposition.

    Parameters
    ----------
    X : ndarray
        Snapshot matrix of shape (num_snapshots, N)

    r : int
        Number of POD modes to keep

    Returns
    -------
    V : ndarray
        POD basis matrix of shape (N, r)
    """

    # Perform Singular Value Decomposition
    U, S, Vt = np.linalg.svd(X, full_matrices=False)

    # POD basis
    V = Vt.T[:, :r]

    return V