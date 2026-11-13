"""Canlı demo (sunum/savunma için) — komut satırından tek görüntüde algoritma karşılaştırması.

Örnekler:
    python demo.py                                   # S2, %10 karışık gürültü, temel yöntemler
    python demo.py --image S3 --level 0.2 --seed 7   # farklı görüntü / gürültü / tohum
    python demo.py --image camera --c 3 --noise salt_pepper --level 0.15
    python demo.py --file benim_resmim.png --c 3     # kendi görüntünüz
    python demo.py --algs FCM FLICM Ours "Ours (median)" --h 2.0 --cp 0.3

Çıktı: demo_output.png (orijinal, gürültülü, MuGIF çıktısı ve her yöntemin segmentasyonu)
ve terminalde metrik tablosu.
"""
import argparse
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from fuzzyseg import filters, metrics, noise, synthetic  # noqa: E402
from fuzzyseg.baselines import ALGORITHMS  # noqa: E402
from fuzzyseg.proposed import epfcm_wli, it2_epfcm_wli  # noqa: E402
from fuzzyseg.utils import normalize01  # noqa: E402

BEST_FILTERS = {"mugif": {"lam": 0.1, "eps": 0.1}, "median": {"size": 9}, "guided": {"radius": 4, "eps": 0.3},
                "bilateral": {"d": 13, "sigma_color": 0.6, "sigma_space": 4.0},
                "nlm": {"h": 0.3, "patch_size": 5, "patch_distance": 6}}


def load_image(args):
    if args.file:
        from skimage import io, color
        from skimage.transform import resize
        im = io.imread(args.file)
        if im.ndim == 3:
            im = color.rgb2gray(im[..., :3])
        im = normalize01(resize(im.astype(float), (args.size, args.size), anti_aliasing=True))
        return im, None, args.c
    if args.image in synthetic.IMAGES:
        img, gt, c = synthetic.get(args.image)
        return img, gt, args.c or c
    import skimage.data as skd
    from skimage.transform import resize
    im = normalize01(resize(getattr(skd, args.image)().astype(float), (args.size, args.size), anti_aliasing=True))
    return im, None, args.c or 3


def build_algs(args):
    kw = dict(h=args.h, CP=args.cp, CF=1 - args.cp, window=args.window)
    algs = dict(ALGORITHMS)
    algs["Ours"] = lambda x, c: it2_epfcm_wli(x, c, **kw)
    algs["Ours-T1"] = lambda x, c: epfcm_wli(x, c, **kw)
    for f in ["median", "guided", "bilateral", "nlm"]:
        algs[f"Ours ({f})"] = (lambda f: lambda x, c: it2_epfcm_wli(x, c, filter_name=f,
                                                                  filter_kw=BEST_FILTERS[f], **kw))(f)

    def flicm_mugif(x, c):
        t0 = time.perf_counter(); z = filters.mugif(x, **BEST_FILTERS["mugif"])
        r = ALGORITHMS["FLICM"](z, c); r.time += time.perf_counter() - t0
        return r
    algs["FLICM+MuGIF"] = flicm_mugif
    return algs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image", default="S2", help="S1|S2|S3|F1|F2 veya skimage görüntüsü (camera, coins, moon)")
    ap.add_argument("--file", default=None, help="kendi görüntü dosyanız")
    ap.add_argument("--c", type=int, default=None, help="küme sayısı")
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--noise", default="mixed", choices=list(noise.NOISES))
    ap.add_argument("--level", type=float, default=0.10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--algs", nargs="+", default=["FCM", "FLICM", "IT2EPFCM", "FLICM+MuGIF", "Ours"])
    ap.add_argument("--h", type=float, default=1.5, help="Eq. (25) h parametresi")
    ap.add_argument("--cp", type=float, default=0.4, help="C_P (C_F = 1 − C_P)")
    ap.add_argument("--window", type=int, default=3, help="komşuluk penceresi")
    ap.add_argument("--out", default="demo_output.png")
    args = ap.parse_args()

    img, gt, c = load_image(args)
    x = noise.add_noise(img, args.noise, args.level, args.seed)
    algs = build_algs(args)
    panels = [("Orijinal", img), (f"{args.noise} {args.level:.0%}", x),
              ("MuGIF çıktısı ζ", filters.mugif(x, **BEST_FILTERS["mugif"]))]
    print(f"\nGörüntü={args.file or args.image}  c={c}  gürültü={args.noise} {args.level}  tohum={args.seed}\n")
    print(f"{'Yöntem':16s} {'SA':>7s} {'NMI':>7s} {'Jaccard':>8s} {'PSNR':>7s} {'EI':>7s} {'süre(s)':>8s} {'iter':>5s}")
    for name in args.algs:
        r = algs[name](x, c)
        m = metrics.evaluate(r.labels, gt, img)
        g = lambda k, d=4: f"{m[k]:.{d}f}" if k in m else "-"  # noqa: E731
        print(f"{name:16s} {g('SA'):>7s} {g('NMI'):>7s} {g('Jaccard'):>8s} {g('PSNR', 2):>7s} {g('EI', 3):>7s} "
              f"{r.time:8.2f} {r.n_iter:5d}")
        panels.append((name, r.labels / max(c - 1, 1)))
    fig, axes = plt.subplots(1, len(panels), figsize=(2.3 * len(panels), 2.6))
    for ax, (t, im) in zip(axes, panels):
        ax.imshow(im, cmap="gray", vmin=0, vmax=1, interpolation="nearest"); ax.set_title(t, fontsize=8); ax.axis("off")
    fig.tight_layout(); fig.savefig(args.out, dpi=150)
    print(f"\nŞekil kaydedildi: {args.out}")


if __name__ == "__main__":
    main()
