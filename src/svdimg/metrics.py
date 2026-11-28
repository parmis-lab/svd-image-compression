"""Image quality metrics."""
import numpy as np
from skimage.metrics import structural_similarity


def psnr(a, b, peak=255.0):
    mse = np.mean((np.asarray(a, float) - np.asarray(b, float)) ** 2)
    return float("inf") if mse == 0 else float(10 * np.log10(peak ** 2 / mse))


def ssim(a, b, peak=255.0):
    a, b = np.asarray(a, float), np.asarray(b, float)
    axis = 2 if a.ndim == 3 else None
    return float(structural_similarity(a, b, data_range=peak, channel_axis=axis))


def rel_error(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.linalg.norm(a - b) / np.linalg.norm(a))
