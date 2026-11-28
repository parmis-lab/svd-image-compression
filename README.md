# svdimg: image compression with the SVD, benchmarked

[![tests](https://github.com/parmis-lab/svd-image-compression/actions/workflows/ci.yml/badge.svg)](https://github.com/parmis-lab/svd-image-compression/actions)

A small, tested Python package that compresses images with **truncated, blockwise and randomized SVD**, plus a set of reproducible experiments that answer practical questions:

- How many singular values does an image need, and can the rank be chosen *automatically* for a target quality?
- Does blockwise SVD beat a single global SVD at equal storage?
- How much faster is randomized SVD, and what does it cost in accuracy?
- How should color images be handled?
- Honestly, how does SVD compression compare with **JPEG**?

![Rank-k reconstructions](docs/figures/reconstructions.png)

## Background

A grayscale image is a matrix `A` (m x n). Its SVD is `A = U S Vᵀ` with singular values `s₁ ≥ s₂ ≥ … ≥ 0`. Keeping the `k` largest gives

```
A_k = s₁u₁v₁ᵀ + … + s_k u_k v_kᵀ
```

By the Eckart–Young theorem `A_k` is the best rank-k approximation in the Frobenius and spectral norms, and the error is exactly `‖A − A_k‖²_F = Σ_{i>k} sᵢ²`. Storing the factors takes `k(m+n+1)` numbers instead of `mn`, so the compression ratio is `CR = mn / (k(m+n+1))`.

Each term `sᵢuᵢvᵢᵀ` is a rank-1 "layer" of the image: the first layers hold broad structure, later ones fine detail.

![Rank-1 layers](docs/figures/layers.png)

## Findings

All numbers come from `experiments/run_all.py` (`docs/results.json`). Test images: *cameraman* (512x512, grayscale) and *chelsea* (451x300, RGB), both from scikit-image's standard test data.

### 1. Rank sweep (cameraman)

| k | stored numbers | CR | PSNR (dB) | SSIM |
|---:|---:|---:|---:|---:|
| 1 | 1,025 | 255.8 : 1 | 13.6 | 0.463 |
| 5 | 5,125 | 51.2 : 1 | 20.0 | 0.557 |
| 10 | 10,250 | 25.6 : 1 | 22.1 | 0.597 |
| 20 | 20,500 | 12.8 : 1 | 24.6 | 0.656 |
| 50 | 51,250 | 5.1 : 1 | 28.6 | 0.778 |
| 100 | 102,500 | 2.6 : 1 | 32.8 | 0.885 |

Quality improves slowly: doubling k from 50 to 100 doubles storage for about +4 dB.

### 2. Choosing k automatically

Because the error is `Σ_{i>k} sᵢ²`, the PSNR of every rank is known from the singular values alone, with no reconstruction needed (`psnr_curve`, `rank_for_psnr`; a test checks this against direct reconstruction).

| target PSNR | 25 dB | 30 dB | 35 dB | 40 dB |
|---|---:|---:|---:|---:|
| smallest k | 23 | 65 | 133 | 204 |

Cumulative energy is a poor criterion on its own: **95% of the energy is reached at k = 3**, yet that image is unrecognizable (17.8 dB). The first singular value mostly encodes the mean brightness. Rank selection should use PSNR/SSIM or the compression budget instead.

![Spectrum](docs/figures/spectrum.png)

### 3. Global vs. blockwise SVD, and JPEG

Rate-distortion at equal storage, counting factors as float16 (bits per pixel on the x-axis):

![Rate-distortion](docs/figures/rate_distortion.png)

- **Global SVD beats blockwise SVD** (16x16 and 32x32 tiles) at equal storage on this image. The hypothesis that tiles are "locally simpler" does not pay off.
- **JPEG is far better than any SVD variant**: roughly 10 dB higher PSNR at the same bit rate (e.g. 35.1 dB at 1.05 bpp for JPEG q75, against 23.8 dB at 1.0 bpp for global SVD). SVD ignores local structure and has no entropy coding or perceptual quantization. Its value is as a clear, analyzable model of low-rank structure, not as a competitive codec.

Caveat: the PSNR for the float16 curves is measured on unrounded factors; the effect of float16 rounding was not measured.

### 4. Randomized SVD (2048 x 2048 upscaled cameraman)

| k | exact SVD | randomized | speed-up | error vs. optimal |
|---:|---:|---:|---:|---:|
| 20 | 4.16 s | 0.069 s | 60x | +0.10% |
| 50 | 4.16 s | 0.108 s | 39x | +0.87% |
| 100 | 4.16 s | 0.197 s | 21x | +1.36% |

Randomized SVD (Halko–Martinsson–Tropp, 2 power iterations) is one to two orders of magnitude faster for small k while staying within about 1.4% of the optimal Frobenius error. Timings are best-of-N on one machine, so treat them as indicative.

### 5. Color images

SVD on each RGB channel wastes rank on chroma detail the eye barely notices. Converting to YCbCr and giving the chroma channels a quarter of the luma rank gives better quality at **identical storage** (15 : 1): **29.1 dB vs 26.3 dB PSNR** and **SSIM 0.78 vs 0.68**.

![Color comparison](docs/figures/color_compare.png)

![Color trade-off](docs/figures/color_tradeoff.png)

## Installation and usage

```bash
git clone https://github.com/parmis-lab/svd-image-compression
cd svd-image-compression
pip install -e ".[dev]"
pytest
```

Command line:

```bash
svdimg compress images/cameraman.png -k 50 -o out.png
svdimg compress images/cameraman.png --psnr 30             # smallest rank reaching 30 dB
svdimg compress images/cameraman.png --ratio 10            # best quality at 10:1
svdimg compress images/chelsea.png --mode ycbcr -k 24 -o cat.png
```

Python:

```python
import numpy as np
from PIL import Image
from svdimg import svd_factors, reconstruct, rank_for_psnr, psnr

A = np.asarray(Image.open("images/cameraman.png").convert("L"), float)
U, s, Vt = svd_factors(A)
k = rank_for_psnr(s, *A.shape, target_db=30)
print(k, psnr(A, reconstruct(U, s, Vt, k)))
```

Reproduce every figure and number: `python experiments/run_all.py`.

## Project structure

```
src/svdimg/      core.py (SVD, rank selection, randomized SVD), blocks.py, color.py, metrics.py, cli.py
tests/           11 tests: Eckart-Young identity, analytic PSNR, rank selection, randomized SVD, blocks, color
experiments/     run_all.py reproduces docs/figures and docs/results.json
matlab/          reference MATLAB implementation of the basic rank sweep
.github/         CI running the tests on Python 3.10-3.12
```

## Limitations and possible extensions

- Only global, blockwise and color variants of plain SVD are covered; no quantization or entropy coding of the factors.
- Results are from two test images; conclusions about block SVD in particular may differ for other content.
- Ideas: quantize the factors to 8 bits, adaptive per-block rank, robust PCA, compare with DCT/wavelet truncation.

## License

MIT, see [LICENSE](LICENSE).
