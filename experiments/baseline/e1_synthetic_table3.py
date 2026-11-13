"""E1 — Referans makale Tablo 3'ün yeniden üretimi.

Sentetik S1 (2 sınıf), S2 (4 sınıf), S3 (3 sınıf); %10 karışık gürültü.
Makale tek koşu raporluyor; burada 5 farklı gürültü tohumu (0–4) ile
ortalama ± std verilir.

Çıktılar:
    results/tables/e1_raw.csv            her koşunun metrikleri
    results/tables/e1_summary.csv        ortalama ± std
    results/tables/e1_vs_paper.csv       SA/NMI/Precision/Jaccard: bizim vs makale
    results/figures/e1_segmentations.png Fig. 3 benzeri görsel karşılaştırma (tohum 0)

Çalıştırma:  python experiments/baseline/e1_synthetic_table3.py [--seeds 5]
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from fuzzyseg.experiment import (ROOT, FIGS, TABLES, fmt_mean_std, make_noisy, run_one,  # noqa: E402
                                 save_grid, seg_to_gray, summarize)

ALGS = ["FCM", "PFCM", "FLICM", "IT2FCM", "IT2PFCM", "IT2EPFCM", "Ours"]
IMAGES = ["S1", "S2", "S3"]


def main(n_seeds):
    rows, grid = [], []
    for name in IMAGES:
        for seed in range(n_seeds):
            img, gt, c, x = make_noisy(name, "mixed", 0.10, seed)
            gridrow = [img, x] if seed == 0 else None
            for alg in ALGS:
                m, r = run_one(alg, x, c, gt, img)
                rows.append(dict(image=name, seed=seed, algorithm=alg, **m))
                if gridrow is not None:
                    gridrow.append(seg_to_gray(r.labels, c))
                print(f"{name} s{seed} {alg:9s} SA={m['SA']:.4f} t={m['time']:.1f}s", flush=True)
            if gridrow is not None:
                grid.append(gridrow)
    df = pd.DataFrame(rows)
    df.to_csv(TABLES / "e1_raw.csv", index=False)
    mean, std = summarize(df, ["image", "algorithm"])
    fmt_mean_std(mean, std).to_csv(TABLES / "e1_summary.csv")

    # makaleyle karşılaştırma
    paper = pd.read_csv(ROOT / "data/paper_results/table3_synthetic.csv")
    comp = []
    for _, p in paper.iterrows():
        for alg in ["PFCM", "FLICM", "IT2FCM", "IT2PFCM", "IT2EPFCM", "Ours"]:
            ours = mean.loc[(p.image, alg), p.metric]
            comp.append(dict(image=p.image, metric=p.metric, algorithm=alg,
                             paper=p[alg], reproduced=round(ours, 4), diff=round(ours - p[alg], 4)))
    pd.DataFrame(comp).to_csv(TABLES / "e1_vs_paper.csv", index=False)

    save_grid(grid, ["Orijinal", "%10 gürültü"] + ALGS, FIGS / "e1_segmentations.png", row_titles=IMAGES)
    print(mean[["SA", "NMI", "Jaccard", "time"]].round(4))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    main(ap.parse_args().seeds)
