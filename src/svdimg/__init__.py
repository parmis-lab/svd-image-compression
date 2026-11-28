"""svdimg: image compression with truncated, blockwise and randomized SVD."""
from .core import (svd_factors, reconstruct, stored_numbers, compression_ratio,
                   max_rank_for_ratio, psnr_curve, rank_for_psnr, rank_for_energy,
                   randomized_svd)
from .metrics import psnr, ssim, rel_error
from .blocks import block_svd_reconstruct, block_stored_numbers
from .color import compress_rgb, compress_ycbcr

__version__ = "0.1.0"
