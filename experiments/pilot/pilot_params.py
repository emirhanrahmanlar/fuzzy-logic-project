"""Pilot deney: makalede verilmeyen parametrelerin (w_mode, h) seçimi.

Sızıntıyı önlemek için YALNIZCA ayarlama görüntüleri (F1, F2) ve test
deneylerinde kullanılmayan tohumlar (100, 101) kullanılır.
Çıktı: results/tables/pilot_params.csv
"""
import itertools, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from fuzzyseg import synthetic, noise, metrics
from fuzzyseg.proposed import it2_epfcm_wli

rows = []
for w_mode, h in itertools.product(["none", "pair01", "pair255", "sum01", "sum255"], [1.1, 1.5, 2.0, 3.0]):
    for name, seed in itertools.product(["F1", "F2"], [100, 101]):
        img, gt, c = synthetic.get(name)
        x = noise.add_noise(img, "mixed", 0.10, seed=seed)
        r = it2_epfcm_wli(x, c, w_mode=w_mode, h=h)
        m = metrics.evaluate(r.labels, gt, img)
        rows.append(dict(w_mode=w_mode, h=h, image=name, seed=seed, iters=r.n_iter, time=r.time, **m))
    d = pd.DataFrame(rows); last = d[(d.w_mode == w_mode) & (d.h == h)]
    print(f"{w_mode:8s} h={h:<4} SA={last.SA.mean():.4f} NMI={last.NMI.mean():.4f} it={last.iters.mean():.1f}", flush=True)
out = Path(__file__).resolve().parents[2] / "results/tables/pilot_params.csv"
pd.DataFrame(rows).to_csv(out, index=False)
summary = pd.DataFrame(rows).groupby(["w_mode", "h"])[["SA", "NMI", "Jaccard", "iters"]].mean()
print(summary.sort_values("SA", ascending=False).head(8))
