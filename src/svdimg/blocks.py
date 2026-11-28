"""Block-wise SVD: apply a rank-k SVD to every b x b tile independently.

Hypothesis: tiles are locally simpler than the whole image, so a low rank per tile
might beat one global low-rank model. In the benchmark (experiments/run_all.py) it
does not pay off at equal storage on natural images, which is itself a useful result.
"""
import numpy as np


def block_svd_reconstruct(A, block, k):
    A = np.asarray(A, dtype=float)
    m, n = A.shape
    P = np.pad(A, ((0, (-m) % block), (0, (-n) % block)), mode="edge")
    out = np.empty_like(P)
    for i in range(0, P.shape[0], block):
        for j in range(0, P.shape[1], block):
            U, s, Vt = np.linalg.svd(P[i:i + block, j:j + block], full_matrices=False)
            out[i:i + block, j:j + block] = (U[:, :k] * s[:k]) @ Vt[:k]
    return np.clip(out[:m, :n], 0, 255)


def block_stored_numbers(m, n, block, k):
    """Each tile stores k*(2*block + 1) numbers."""
    tiles = -(-m // block) * -(-n // block)
    return tiles * k * (2 * block + 1)
