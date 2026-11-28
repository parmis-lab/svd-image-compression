"""Reproduce every figure and number in the README.   python experiments/run_all.py"""
import io, json, pathlib, time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from svdimg import *

ROOT = pathlib.Path(__file__).resolve().parents[1]
FIG = ROOT / "docs" / "figures"; FIG.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": .3, "axes.spines.top": False, "axes.spines.right": False})
gray = np.asarray(Image.open(ROOT / "images" / "cameraman.png").convert("L"), float)
rgb = np.asarray(Image.open(ROOT / "images" / "chelsea.png").convert("RGB"))
m, n = gray.shape
U, s, Vt = svd_factors(gray)
R = {}

# ---- 1. rank sweep ---------------------------------------------------------
ks = [1, 2, 3, 5, 10, 20, 50, 100]
rows = []
for k in ks:
    Ak = reconstruct(U, s, Vt, k)
    rows.append(dict(k=k, stored=stored_numbers(m, n, k), cr=compression_ratio(m, n, k),
                     psnr=psnr(gray, Ak), ssim=ssim(gray, Ak), rel_err=rel_error(gray, Ak)))
R["rank_sweep"] = rows
fig, ax = plt.subplots(2, 5, figsize=(15, 6.4)); ax = ax.ravel()
ax[0].imshow(gray, cmap="gray", vmin=0, vmax=255); ax[0].set_title("Original")
for a, r in zip(ax[1:], rows):
    a.imshow(reconstruct(U, s, Vt, r["k"]), cmap="gray", vmin=0, vmax=255)
    a.set_title(f"k={r['k']}  {r['psnr']:.1f} dB  {r['cr']:.1f}:1", fontsize=9)
for a in ax: a.axis("off")
plt.tight_layout(); plt.savefig(FIG / "reconstructions.png", dpi=100); plt.close()

# rank targets from the spectrum (no reconstruction needed)
R["rank_for_psnr"] = {str(t): rank_for_psnr(s, m, n, t) for t in (25, 30, 35, 40)}
R["rank_for_energy"] = {str(f): rank_for_energy(s, f) for f in (0.95, 0.99, 0.999)}

# ---- 2. spectrum, PSNR curve, and the rank-1 "layers" ----------------------
curve = psnr_curve(s, m, n)
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
ax[0].semilogy(s); ax[0].set(xlabel="index i", ylabel=r"$\sigma_i$", title="Singular values")
ax[1].plot(np.arange(1, 201), curve[:200]); ax[1].set(xlabel="rank k", ylabel="PSNR (dB)", title="PSNR from the spectrum alone")
for t in (30, 35): ax[1].axhline(t, ls="--", c="gray", lw=.8)
ce = np.cumsum(s ** 2) / np.sum(s ** 2)
ax[2].plot(np.arange(1, 201), ce[:200]); ax[2].set(xlabel="rank k", ylabel="cumulative energy", title="Cumulative energy (misleading alone)")
plt.tight_layout(); plt.savefig(FIG / "spectrum.png", dpi=100); plt.close()

fig, ax = plt.subplots(1, 5, figsize=(15, 3.3))
for i, a in enumerate(ax):
    a.imshow(s[i] * np.outer(U[:, i], Vt[i]), cmap="gray"); a.axis("off")
    a.set_title(rf"$\sigma_{i+1}u_{i+1}v_{i+1}^T$, $\sigma$={s[i]:.0f}", fontsize=9)
plt.tight_layout(); plt.savefig(FIG / "layers.png", dpi=100); plt.close()

# ---- 3. global vs blockwise SVD vs JPEG (grayscale) ------------------------
def jpeg(q):
    buf = io.BytesIO(); Image.fromarray(gray.astype(np.uint8)).save(buf, "JPEG", quality=q)
    dec = np.asarray(Image.open(io.BytesIO(buf.getvalue())), float)
    return 8 * buf.tell() / (m * n), psnr(gray, dec)

bpp = lambda numbers, bits: bits * numbers / (m * n)
glob = [(k, bpp(stored_numbers(m, n, k), 32), bpp(stored_numbers(m, n, k), 16), psnr(gray, reconstruct(U, s, Vt, k)))
        for k in [1, 2, 3, 5, 8, 12, 16, 24, 32, 48, 64, 96, 128]]
blk = {}
for b in (16, 32):
    pts = []
    for k in range(1, int(b * b / (2 * b + 1)) + 1):
        pts.append((k, bpp(block_stored_numbers(m, n, b, k), 16), psnr(gray, block_svd_reconstruct(gray, b, k))))
    blk[b] = pts
jp = [jpeg(q) + (q,) for q in (5, 10, 20, 30, 40, 50, 60, 75, 90)]
R["vs_jpeg"] = dict(global_svd=[dict(k=k, bpp_fp32=a, bpp_fp16=b_, psnr=p) for k, a, b_, p in glob],
                    block_svd={str(b): [dict(k=k, bpp_fp16=x, psnr=p) for k, x, p in v] for b, v in blk.items()},
                    jpeg=[dict(q=q, bpp=x, psnr=p) for x, p, q in jp])
plt.figure(figsize=(7.5, 5))
plt.plot([g[1] for g in glob], [g[3] for g in glob], "o-", label="global SVD (float32)")
plt.plot([g[2] for g in glob], [g[3] for g in glob], "o-", label="global SVD (float16)")
for b, v in blk.items(): plt.plot([x[1] for x in v], [x[2] for x in v], "s-", label=f"block SVD {b}x{b} (float16)")
plt.plot([j[0] for j in jp], [j[1] for j in jp], "k^-", label="JPEG")
plt.xlim(0, 6); plt.ylim(10, 45); plt.xlabel("bits per pixel"); plt.ylabel("PSNR (dB)")
plt.title("Rate-distortion: SVD variants vs JPEG (cameraman)"); plt.legend(); plt.tight_layout()
plt.savefig(FIG / "rate_distortion.png", dpi=100); plt.close()

# ---- 4. randomized vs exact SVD on a large matrix --------------------------
big = np.asarray(Image.fromarray(gray.astype(np.uint8)).resize((2048, 2048), Image.LANCZOS), float)
def best_time(f, rep=3):
    t = []
    for _ in range(rep):
        t0 = time.perf_counter(); out = f(); t.append(time.perf_counter() - t0)
    return min(t), out
t_full, (Ub, sb, Vb) = best_time(lambda: svd_factors(big), 2)
rnd = []
for k in (20, 50, 100):
    t_r, (Ur, sr, Vr) = best_time(lambda: randomized_svd(big, k, n_iter=2))
    e_ex = np.linalg.norm(big - (Ub[:, :k] * sb[:k]) @ Vb[:k]); e_r = np.linalg.norm(big - (Ur * sr) @ Vr)
    rnd.append(dict(k=k, t_exact=t_full, t_rand=t_r, speedup=t_full / t_r, err_ratio=e_r / e_ex))
R["randomized"] = dict(size=2048, rows=rnd)

# ---- 5. color: per-channel RGB vs YCbCr with low-rank chroma ---------------
mc, nc, _ = rgb.shape
rgb_pts, ycc_pts = [], []
for k in (2, 4, 8, 12, 16, 24, 32, 48, 64):
    o, st = compress_rgb(rgb, k); rgb_pts.append((3 * mc * nc / st, psnr(rgb, o), ssim(rgb, o), k))
    o, st = compress_ycbcr(rgb, k, max(1, k // 4)); ycc_pts.append((3 * mc * nc / st, psnr(rgb, o), ssim(rgb, o), k))
R["color"] = dict(rgb=[dict(cr=a, psnr=b, ssim=c, k=k) for a, b, c, k in rgb_pts],
                  ycbcr=[dict(cr=a, psnr=b, ssim=c, k=k) for a, b, c, k in ycc_pts])
plt.figure(figsize=(7, 4.6))
plt.plot([p[0] for p in rgb_pts], [p[1] for p in rgb_pts], "o-", label="RGB, same rank per channel")
plt.plot([p[0] for p in ycc_pts], [p[1] for p in ycc_pts], "o-", label="YCbCr, chroma rank = luma rank / 4")
plt.xscale("log"); plt.xlabel("compression ratio (stored numbers)"); plt.ylabel("PSNR (dB)")
plt.title("Color: RGB vs luma/chroma SVD (chelsea)"); plt.legend(); plt.tight_layout()
plt.savefig(FIG / "color_tradeoff.png", dpi=100); plt.close()
# side by side at roughly equal storage
oR, sR = compress_rgb(rgb, 12); oY, sY = compress_ycbcr(rgb, 24, 6)
R["color_pair"] = dict(rgb=dict(k=12, cr=3 * mc * nc / sR, psnr=psnr(rgb, oR), ssim=ssim(rgb, oR)),
                       ycbcr=dict(k_luma=24, k_chroma=6, cr=3 * mc * nc / sY, psnr=psnr(rgb, oY), ssim=ssim(rgb, oY)))
fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
for a, im, t in zip(ax, (rgb, oR, oY), ("Original", f"RGB k=12: {R['color_pair']['rgb']['cr']:.1f}:1, {R['color_pair']['rgb']['psnr']:.1f} dB",
                                      f"YCbCr k=24/6: {R['color_pair']['ycbcr']['cr']:.1f}:1, {R['color_pair']['ycbcr']['psnr']:.1f} dB")):
    a.imshow(im); a.set_title(t, fontsize=9); a.axis("off")
plt.tight_layout(); plt.savefig(FIG / "color_compare.png", dpi=100); plt.close()

json.dump(R, open(ROOT / "docs" / "results.json", "w"), indent=1)
print(json.dumps({k: R[k] for k in ("rank_for_psnr", "rank_for_energy", "randomized", "color_pair")}, indent=1))
