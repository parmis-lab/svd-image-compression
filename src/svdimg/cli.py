"""Command line interface:  svdimg compress IMAGE  [-k K | --psnr DB | --energy F | --ratio R]"""
import argparse
import sys

import numpy as np
from PIL import Image

from . import core, metrics, color


def _choose_k(s, m, n, a):
    if a.k:
        return a.k
    if a.psnr:
        k = core.rank_for_psnr(s, m, n, a.psnr)
        if k is None:
            sys.exit(f"PSNR {a.psnr} dB is not reachable")
        return k
    if a.energy:
        return core.rank_for_energy(s, a.energy)
    if a.ratio:
        return core.max_rank_for_ratio(m, n, a.ratio)
    sys.exit("give one of -k, --psnr, --energy, --ratio")


def compress(a):
    img = Image.open(a.image)
    if a.mode == "gray":
        A = np.asarray(img.convert("L"), dtype=float)
        m, n = A.shape
        U, s, Vt = core.svd_factors(A)
        k = _choose_k(s, m, n, a)
        R = core.reconstruct(U, s, Vt, k)
        stored = core.stored_numbers(m, n, k)
        ref, out, total = A, R.round().astype(np.uint8), m * n
        desc = f"rank k={k}"
    else:
        rgb = np.asarray(img.convert("RGB"))
        m, n, _ = rgb.shape
        # choose the luma rank on the luminance channel, then derive the chroma rank
        _, s, _ = core.svd_factors(np.asarray(img.convert("L"), dtype=float))
        k = _choose_k(s, m, n, a)
        if a.mode == "rgb":
            out, stored = color.compress_rgb(rgb, k)
            desc = f"rank k={k} per channel"
        else:
            kc = max(1, k // a.chroma_div)
            out, stored = color.compress_ycbcr(rgb, k, kc)
            desc = f"luma k={k}, chroma k={kc}"
        ref, total = rgb.astype(float), 3 * m * n
    if a.output:
        Image.fromarray(out).save(a.output)
    print(f"{desc}: stored {stored:,} of {total:,} numbers "
          f"(ratio {total / stored:.2f}:1), PSNR {metrics.psnr(ref, out):.2f} dB, "
          f"SSIM {metrics.ssim(ref, out):.4f}")


def main(argv=None):
    p = argparse.ArgumentParser(prog="svdimg", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("compress", help="compress an image with a truncated SVD")
    c.add_argument("image")
    c.add_argument("-o", "--output")
    c.add_argument("--mode", choices=["gray", "rgb", "ycbcr"], default="gray")
    c.add_argument("--chroma-div", type=int, default=4, help="ycbcr: chroma rank = luma rank // this")
    g = c.add_mutually_exclusive_group(required=True)
    g.add_argument("-k", type=int)
    g.add_argument("--psnr", type=float, help="smallest rank reaching this PSNR (dB)")
    g.add_argument("--energy", type=float, help="smallest rank capturing this energy fraction")
    g.add_argument("--ratio", type=float, help="largest rank still giving this compression ratio")
    c.set_defaults(func=compress)
    a = p.parse_args(argv)
    a.func(a)


if __name__ == "__main__":
    main()
