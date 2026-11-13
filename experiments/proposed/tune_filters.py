"""Katkı B hazırlığı: alternatif ön-filtrelerin parametre ayarı.

MuGIF ile AYNI protokol (adil karşılaştırma): ayarlama görüntüleri F1, F2,
%10 karışık gürültü, tohumlar 100–101; ölçüt filtre çıktısının gürültüsüz
görüntüye PSNR'si. Test görüntüleri (S1–S3) kullanılmaz.
Çıktı: results/tables/filter_tuning.csv ve en iyi parametreler (JSON).
"""
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from fuzzyseg import filters, metrics, noise, synthetic  # noqa: E402
from fuzzyseg.experiment import TABLES  # noqa: E402

GRIDS = {
    "mugif": [dict(lam=l, eps=e) for l, e in itertools.product([0.05, 0.1, 0.3], [0.05, 0.1, 0.2])],
    "guided": [dict(radius=r, eps=e) for r, e in itertools.product([2, 4, 6, 8], [0.01, 0.04, 0.1, 0.3])],
    "bilateral": [dict(d=d, sigma_color=sc, sigma_space=ss)
                  for d, sc, ss in itertools.product([5, 9, 13], [0.1, 0.3, 0.6], [2.0, 4.0])],
    "nlm": [dict(h=h, patch_size=5, patch_distance=pd_) for h, pd_ in itertools.product([0.1, 0.2, 0.3, 0.45], [4, 6])],
    "median": [dict(size=s) for s in [3, 5, 7, 9]],
}

cases = []
for name, seed in itertools.product(["F1", "F2"], [100, 101]):
    img, _, _ = synthetic.get(name)
    cases.append((img, noise.add_noise(img, "mixed", 0.10, seed)))

rows, best = [], {}
for fname, grid in GRIDS.items():
    for kw in grid:
        ps = [metrics.psnr(img, filters.apply(x, fname, **kw)) for img, x in cases]
        rows.append(dict(filter=fname, params=json.dumps(kw), psnr=float(np.mean(ps))))
    sub = [r for r in rows if r["filter"] == fname]
    b = max(sub, key=lambda r: r["psnr"])
    best[fname] = json.loads(b["params"])
    print(f"{fname:10s} best {b['params']}  PSNR={b['psnr']:.2f}", flush=True)

pd.DataFrame(rows).to_csv(TABLES / "filter_tuning.csv", index=False)
(TABLES / "filter_best_params.json").write_text(json.dumps(best, indent=2))
