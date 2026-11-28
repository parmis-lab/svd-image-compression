"""Color images: per-channel RGB SVD vs. luma/chroma (YCbCr) SVD with a smaller chroma rank."""
import numpy as np
from PIL import Image

from .core import svd_factors, reconstruct, stored_numbers


def _channel(ch, k):
    U, s, Vt = svd_factors(ch)
    return reconstruct(U, s, Vt, k, clip=False)


def compress_rgb(img, k):
    """Rank-k SVD on each of R, G, B. Returns (uint8 image, stored numbers)."""
    img = np.asarray(img, dtype=float)
    m, n, _ = img.shape
    out = np.stack([_channel(img[..., c], k) for c in range(3)], axis=-1)
    return np.clip(out, 0, 255).round().astype(np.uint8), 3 * stored_numbers(m, n, k)


def compress_ycbcr(img, k_luma, k_chroma):
    """Rank-k_luma on Y, rank-k_chroma on Cb and Cr (the eye is less sensitive to chroma)."""
    arr = np.asarray(Image.fromarray(np.asarray(img, dtype=np.uint8)).convert("YCbCr"), dtype=float)
    m, n, _ = arr.shape
    ks = (k_luma, k_chroma, k_chroma)
    out = np.stack([_channel(arr[..., c], ks[c]) for c in range(3)], axis=-1)
    out = np.clip(out, 0, 255).round().astype(np.uint8)
    rgb = np.asarray(Image.fromarray(out, mode="YCbCr").convert("RGB"))
    return rgb, sum(stored_numbers(m, n, k) for k in ks)
