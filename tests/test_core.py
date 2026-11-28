import numpy as np
import pytest
from svdimg import (svd_factors, reconstruct, psnr_curve, rank_for_psnr, rank_for_energy,
                    randomized_svd, psnr, block_svd_reconstruct, block_stored_numbers,
                    compress_rgb, compress_ycbcr, compression_ratio, max_rank_for_ratio)


@pytest.fixture(scope="module")
def img():
    rng = np.random.default_rng(1)
    x = np.linspace(0, 1, 64)
    base = 120 + 80 * np.outer(np.sin(3 * x), np.cos(2 * x)) + 30 * np.outer(x, x[::-1])
    return np.clip(base + rng.normal(0, 3, base.shape), 0, 255)


def test_full_rank_is_exact(img):
    U, s, Vt = svd_factors(img)
    assert np.allclose(reconstruct(U, s, Vt, len(s), clip=False), img)


def test_eckart_young_error_identity(img):
    U, s, Vt = svd_factors(img)
    for k in (1, 5, 20):
        err = np.linalg.norm(img - reconstruct(U, s, Vt, k, clip=False)) ** 2
        assert err == pytest.approx(np.sum(s[k:] ** 2))


def test_analytic_psnr_matches_unclipped_reconstruction(img):
    U, s, Vt = svd_factors(img)
    curve = psnr_curve(s, *img.shape)
    for k in (2, 8, 30):
        direct = psnr(img, reconstruct(U, s, Vt, k, clip=False))
        assert curve[k - 1] == pytest.approx(direct, abs=1e-6)


def test_rank_for_psnr_is_minimal(img):
    _, s, _ = svd_factors(img)
    k = rank_for_psnr(s, *img.shape, 40.0)
    curve = psnr_curve(s, *img.shape)
    assert curve[k - 1] >= 40.0 and (k == 1 or curve[k - 2] < 40.0)


def test_rank_for_energy(img):
    _, s, _ = svd_factors(img)
    k = rank_for_energy(s, 0.999)
    c = np.cumsum(s ** 2) / np.sum(s ** 2)
    assert c[k - 1] >= 0.999 and (k == 1 or c[k - 2] < 0.999)


def test_randomized_svd_close_to_exact(img):
    U, s, Vt = svd_factors(img)
    Ur, sr, Vtr = randomized_svd(img, 5, n_iter=3)
    exact = np.linalg.norm(img - (U[:, :5] * s[:5]) @ Vt[:5])
    approx = np.linalg.norm(img - (Ur * sr) @ Vtr)
    assert approx <= 1.05 * exact


def test_block_full_rank_is_exact(img):
    assert np.allclose(block_svd_reconstruct(img, 16, 16), img)


def test_block_handles_non_multiple_sizes(img):
    out = block_svd_reconstruct(img[:50, :41], 16, 3)
    assert out.shape == (50, 41)
    assert block_stored_numbers(50, 41, 16, 3) == 4 * 3 * 3 * 33


def test_ratio_helpers():
    m = n = 512
    k = max_rank_for_ratio(m, n, 10)
    assert compression_ratio(m, n, k) >= 10 > compression_ratio(m, n, k + 1)


def test_color_paths_shapes_and_storage():
    rng = np.random.default_rng(0)
    rgb = rng.integers(0, 256, (40, 30, 3), dtype=np.uint8)
    out, st = compress_rgb(rgb, 4)
    assert out.shape == rgb.shape and st == 3 * 4 * 71
    out2, st2 = compress_ycbcr(rgb, 4, 1)
    assert out2.shape == rgb.shape and st2 == (4 + 1 + 1) * 71


def test_ycbcr_full_rank_roundtrip_is_close():
    rng = np.random.default_rng(0)
    rgb = rng.integers(0, 256, (24, 24, 3), dtype=np.uint8)
    out, _ = compress_ycbcr(rgb, 24, 24)
    assert psnr(rgb, out) > 40
