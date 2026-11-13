"""E2 — Referans makale Tablo 1'in yeniden üretimi (ω ablation, Type-1 vs Type-2).

Makale Fig. 1'deki gibi %5 karışık gürültü; 4 yapılandırma:
    (c) Type-1 model (26), ω = 1        (d) Type-1 model (26), ω ∈ (0,1)
    (e) Type-2 model (40), ω = 1        (f) Type-2 model (40), ω ∈ (0,1)
Görüntüler: F1, F2 (Fig. 1 benzeri) ve S3. Tohumlar 0–4.
Not: F1/F2 pilot ayarlamada %10 gürültü ve 100–101 tohumlarıyla kullanıldı;
burada farklı gürültü seviyesi ve tohumlar kullanılır (raporda belirtilir).

Çıktılar: results/tables/e2_raw.csv, e2_summary.csv, results/figures/e2_omega.png
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from fuzzyseg.experiment import (FIGS, TABLES, fmt_mean_std, make_noisy, run_one,  # noqa: E402
                                 save_grid, seg_to_gray, summarize)

CONFIGS = {
    "(c) T1, ω=1": ("Ours-T1", dict(use_omega=False)),
    "(d) T1, ω":   ("Ours-T1", dict(use_omega=True)),
    "(e) T2, ω=1": ("Ours", dict(use_omega=False)),
    "(f) T2, ω":   ("Ours", dict(use_omega=True)),
}
IMAGES = ["F1", "F2", "S3"]


def main(n_seeds=5):
    rows, grid = [], []
    for name in IMAGES:
        for seed in range(n_seeds):
            img, gt, c, x = make_noisy(name, "mixed", 0.05, seed)
            gridrow = [img, x] if seed == 0 else None
            for cfg, (alg, kw) in CONFIGS.items():
                m, r = run_one(alg, x, c, gt, img, **kw)
                rows.append(dict(image=name, seed=seed, config=cfg, **m))
                if gridrow is not None:
                    gridrow.append(seg_to_gray(r.labels, c))
                print(f"{name} s{seed} {cfg:12s} SA={m['SA']:.4f}", flush=True)
            if gridrow is not None:
                grid.append(gridrow)
    df = pd.DataFrame(rows)
    df.to_csv(TABLES / "e2_raw.csv", index=False)
    mean, std = summarize(df, ["image", "config"])
    fmt_mean_std(mean, std).to_csv(TABLES / "e2_summary.csv")
    save_grid(grid, ["Orijinal", "%5 gürültü"] + list(CONFIGS), FIGS / "e2_omega.png", row_titles=IMAGES)
    print(mean[["SA", "NMI", "Precision", "Jaccard"]].round(4))


if __name__ == "__main__":
    main()
