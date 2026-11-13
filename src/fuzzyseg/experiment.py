"""Deney betiklerinin ortak yardımcıları (çalıştırma, kaydetme, şekil)."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from . import metrics, noise, synthetic  # noqa: E402
from .baselines import ALGORITHMS  # noqa: E402
from .proposed import epfcm_wli, it2_epfcm_wli  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
TABLES = ROOT / "results" / "tables"
FIGS = ROOT / "results" / "figures"

ALL = dict(ALGORITHMS)
ALL["Ours"] = it2_epfcm_wli
ALL["Ours-T1"] = epfcm_wli


def run_one(alg_name, noisy, c, gt=None, clean=None, alg=None, **params):
    """Bir algoritmayı çalıştırıp metrikleri ve sonucu döndürür."""
    f = alg or ALL[alg_name]
    r = f(noisy, c, **params)
    m = metrics.evaluate(r.labels, gt, clean)
    m.update(time=r.time, iters=r.n_iter)
    return m, r


def make_noisy(name, kind, level, seed):
    img, gt, c = synthetic.get(name)
    return img, gt, c, noise.add_noise(img, kind, level, seed)


def seg_to_gray(labels, n_classes):
    return labels / max(n_classes - 1, 1)


def save_grid(rows, col_titles, path, row_titles=None, cell=1.6):
    """rows: [[img, img, ...], ...] gri görüntülerden ızgara şekli."""
    nr, nc = len(rows), len(rows[0])
    fig, axes = plt.subplots(nr, nc, figsize=(cell * nc, cell * nr + 0.4), squeeze=False)
    for i, row in enumerate(rows):
        for j, im in enumerate(row):
            ax = axes[i, j]
            ax.imshow(im, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
            ax.set_xticks([]); ax.set_yticks([])
            if i == 0:
                ax.set_title(col_titles[j], fontsize=8)
            if row_titles and j == 0:
                ax.set_ylabel(row_titles[i], fontsize=8)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def summarize(df, by, metrics_cols=("SA", "NMI", "Precision", "Jaccard", "PSNR", "EI", "time", "iters")):
    cols = [m for m in metrics_cols if m in df.columns]
    g = df.groupby(by)[cols]
    return g.mean(), g.std(ddof=1)


def fmt_mean_std(mean, std, digits=4):
    out = mean.copy().astype(object)
    for c in mean.columns:
        d = 2 if c in ("PSNR", "time", "iters") else digits
        out[c] = [f"{m:.{d}f} ± {s:.{d}f}" if pd.notna(s) else f"{m:.{d}f}"
                  for m, s in zip(mean[c], std[c])]
    return out
