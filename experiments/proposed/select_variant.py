"""Önerilen iyileştirilmiş varyantın sızıntısız seçimi.

C1 sonuçları test görüntülerinde (S1–S3) farklı filtrelerin daha iyi olduğunu
gösterdi; ancak seçim test verisiyle yapılırsa sonuç iyimser olur. Bu betik
seçimi YALNIZCA ayarlama görüntülerinde (F1, F2; %10 gürültü; tohum 100–101)
yapar. Kazanan yapılandırma "Ours+" olarak test deneylerinde (C2) raporlanır.
Çıktı: results/tables/variant_selection.csv
"""
import itertools
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from fuzzyseg import metrics, noise, synthetic  # noqa: E402
from fuzzyseg.experiment import TABLES  # noqa: E402
from fuzzyseg.proposed import it2_epfcm_wli  # noqa: E402

BEST = json.loads((TABLES / "filter_best_params.json").read_text())
rows = []
for filt, lite in itertools.product(["mugif", "guided", "bilateral", "nlm", "median"], [False, True]):
    kw = dict(filter_name=filt, filter_kw=BEST[filt])
    if lite:                                   # A2 yapılandırması: w_X w_ζ ve ω kapalı
        kw.update(w_mode="none", use_omega=False)
    for name, seed in itertools.product(["F1", "F2"], [100, 101]):
        img, gt, c = synthetic.get(name)
        x = noise.add_noise(img, "mixed", 0.10, seed)
        r = it2_epfcm_wli(x, c, **kw)
        rows.append(dict(filter=filt, lite=lite, image=name, seed=seed, time=r.time,
                         **metrics.evaluate(r.labels, gt, img)))
    d = pd.DataFrame(rows); s = d[(d["filter"] == filt) & (d.lite == lite)]
    print(f"{filt:9s} lite={lite!s:5s} SA={s.SA.mean():.4f} t={s.time.mean():.1f}s", flush=True)
df = pd.DataFrame(rows)
df.to_csv(TABLES / "variant_selection.csv", index=False)
summ = df.groupby(["filter", "lite"])[["SA", "NMI", "time"]].mean().sort_values("SA", ascending=False)
print(summ.round(4))
best = summ.index[0]
(TABLES / "variant_selected.json").write_text(json.dumps({"filter": best[0], "lite": bool(best[1])}, indent=2))
print("SEÇİLEN:", best)
