"""Core low-rank (truncated SVD) routines for a 2-D image matrix."""
from __future__ import annotations

import numpy as np


def svd_factors(A):
    """Thin SVD of a matrix: returns U, s, Vt with A = (U * s) @ Vt."""
    return np.linalg.svd(np.asarray(A, dtype=float), full_matrices=False)


def reconstruct(U, s, Vt, k, clip=True):
    """Rank-k reconstruction A_k = sum_{i<=k} s_i u_i v_i^T (optionally clipped to [0, 255])."""
    Ak = (U[:, :k] * s[:k]) @ Vt[:k]
    return np.clip(Ak, 0, 255) if clip else Ak


def stored_numbers(m, n, k):
    """Numbers needed to store a rank-k factorization: k columns of U, k rows of V^T, k values."""
    return k * (m + n + 1)


def compression_ratio(m, n, k):
    """m*n / (k*(m+n+1)). Values below 1 mean the factorization is larger than the image."""
    return m * n / stored_numbers(m, n, k)


def max_rank_for_ratio(m, n, ratio):
    """Largest k whose compression ratio is still >= `ratio`."""
    return max(1, int(np.floor(m * n / (ratio * (m + n + 1)))))


def psnr_curve(s, m, n, peak=255.0):
    """PSNR of the rank-k approximation for k = 1..len(s), from singular values alone.

    By Eckart-Young, ||A - A_k||_F^2 = sum_{i>k} s_i^2, so MSE_k = tail_k / (m*n).
    This ignores clipping to [0, 255] and rounding, so it is a close (slightly
    pessimistic) estimate of the PSNR of the displayed image. Entry j corresponds to k = j + 1.
    """
    e = np.asarray(s, dtype=float) ** 2
    tail = np.concatenate([np.cumsum(e[::-1])[::-1][1:], [0.0]])
    with np.errstate(divide="ignore"):
        return 10 * np.log10(peak ** 2 * m * n / tail)


def rank_for_psnr(s, m, n, target_db):
    """Smallest k whose (unclipped) PSNR reaches `target_db`, or None if unreachable."""
    ok = np.nonzero(psnr_curve(s, m, n) >= target_db)[0]
    return int(ok[0]) + 1 if ok.size else None


def rank_for_energy(s, fraction):
    """Smallest k capturing at least `fraction` of the total energy sum(s_i^2)."""
    c = np.cumsum(np.asarray(s) ** 2) / np.sum(np.asarray(s) ** 2)
    return int(np.searchsorted(c, fraction) + 1)


def randomized_svd(A, k, oversample=10, n_iter=2, seed=0):
    """Randomized truncated SVD (Halko, Martinsson & Tropp, 2011).

    Returns U (m x k), s (k,), Vt (k x n). Much cheaper than a full SVD when k << min(m, n).
    """
    A = np.asarray(A, dtype=float)
    rng = np.random.default_rng(seed)
    Y = A @ rng.standard_normal((A.shape[1], k + oversample))
    for _ in range(n_iter):  # power iterations sharpen the spectrum
        Y, _ = np.linalg.qr(Y)
        Z, _ = np.linalg.qr(A.T @ Y)
        Y = A @ Z
    Q, _ = np.linalg.qr(Y)
    Ub, s, Vt = np.linalg.svd(Q.T @ A, full_matrices=False)
    return (Q @ Ub)[:, :k], s[:k], Vt[:k]
