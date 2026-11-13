"""E4 — Gerçek görüntüler (makale §4.5'e karşılık gelen deney).

BSDS500/AID/MR veri setleri bu ortamdan indirilemediği için scikit-image ile
gelen, lisansı serbest standart görüntüler kullanılır (256×256'ya ölçeklenir):

    camera  (c=3, %10 gürültü)   coins (c=2, %10)   moon (c=3, %10)
    phantom (Shepp–Logan, tıbbi görüntü benzeri, GT'li, c=4, %5)

GT olmayan görüntülerde makaledeki gibi PSNR ve EI (gürültüsüz görüntüye göre);
phantom'da ayrıca SA/NMI/Precision/Jaccard raporlanır. Tohumlar 0–2.

Çıktılar: results/tables/e4_raw.csv, e4_summary.csv, results/figures/e4_real.png
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import skimage.data as skd
from skimage.transform import resize

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from fuzzyseg import filters, metrics, noise  # noqa: E402
from fuzzyseg.baselines import ALGORITHMS  # noqa: E402
from fuzzyseg.experiment import FIGS, TABLES, fmt_mean_std, save_grid, seg_to_gray, summarize  # noqa: E402
from fuzzyseg.proposed import it2_epfcm_wli  # noqa: E402
from fuzzyseg.utils import normalize01  # noqa: E402

BEST = json.loads((TABLES / "filter_best_params.json").read_text())


def load(name):
    if name == "phantom":
        p = resize(skd.shepp_logan_phantom(), (256, 256), order=0, preserve_range=True, anti_aliasing=False)
        p = np.round(p, 3)
        gt = np.select([p < 0.05, p < 0.25, p < 0.5], [0, 1, 2], default=3)
        return p, gt, 4, 0.05
    img = normalize01(resize(getattr(skd, name)().astype(float), (256, 256), anti_aliasing=True))
    return img, None, {"camera": 3, "coins": 2, "moon": 3}[name], 0.10


def flicm_mugif(x, c):
    t0 = time.perf_counter(); z = filters.mugif(x, **BEST["mugif"]); tf = time.perf_counter() - t0
    r = ALGORITHMS["FLICM"](z, c); r.time += tf
    return r


ALGS = {
    "FCM": ALGORITHMS["FCM"], "FLICM": ALGORITHMS["FLICM"], "IT2PFCM": ALGORITHMS["IT2PFCM"],
    "IT2EPFCM": ALGORITHMS["IT2EPFCM"], "Ours": it2_epfcm_wli,
    "FLICM+MuGIF": flicm_mugif,
    "Ours (median)": lambda x, c: it2_epfcm_wli(x, c, filter_name="median", filter_kw=BEST["median"]),
}


def main(n_seeds=3):
    rows, grid = [], []
    for name in ["camera", "coins", "moon", "phantom"]:
        img, gt, c, level = load(name)
        for seed in range(n_seeds):
            x = noise.add_noise(img, "mixed", level, seed)
            gridrow = [img, x] if seed == 0 else None
            for alg, f in ALGS.items():
                r = f(x, c)
                m = metrics.evaluate(r.labels, gt, img)
                rows.append(dict(image=name, seed=seed, algorithm=alg, noise=level, time=r.time,
                                 iters=r.n_iter, **m))
                if gridrow is not None:
                    gridrow.append(seg_to_gray(r.labels, c))
                print(f"{name} s{seed} {alg:14s} PSNR={m['PSNR']:.2f} EI={m['EI']:.3f} t={r.time:.1f}", flush=True)
            if gridrow is not None:
                grid.append(gridrow)
    df = pd.DataFrame(rows)
    df.to_csv(TABLES / "e4_raw.csv", index=False)
    mean, std = summarize(df, ["image", "algorithm"])
    fmt_mean_std(mean, std).to_csv(TABLES / "e4_summary.csv")
    save_grid(grid, ["Orijinal", "Gürültülü"] + list(ALGS), FIGS / "e4_real.png",
              row_titles=["camera", "coins", "moon", "phantom"])
    print(mean[[c for c in ["SA", "PSNR", "EI", "time"] if c in mean]].round(3))


if __name__ == "__main__":
    main()
