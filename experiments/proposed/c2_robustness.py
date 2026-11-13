"""Özgün katkı — C (gürültü robustluğu analizi).

Makale yalnızca tek gürültü seviyesinde ve tek koşu raporluyor. Burada:
  (i)  karışık gürültü seviyesi %0–%25 (adım %5),
  (ii) tekil gürültü türleri: Gauss (var 0.05), tuz-biber (%20), speckle (var 0.2),
3 görüntü (S1–S3) × 3 tohum üzerinde ortalama SA ve std.

Çıktılar: results/tables/c2_raw.csv, c2_level_summary.csv, c2_type_summary.csv,
          results/figures/c2_robustness.png
"""
import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from fuzzyseg import filters, metrics  # noqa: E402
from fuzzyseg.baselines import ALGORITHMS  # noqa: E402
from fuzzyseg.experiment import FIGS, TABLES, make_noisy  # noqa: E402
from fuzzyseg.proposed import it2_epfcm_wli  # noqa: E402

BEST = json.loads((TABLES / "filter_best_params.json").read_text())


def prefiltered(alg):
    def run(x, c):
        t0 = time.perf_counter(); z = filters.mugif(x, **BEST["mugif"]); tf = time.perf_counter() - t0
        r = ALGORITHMS[alg](z, c); r.time += tf
        return r
    return run


ALGS = {
    "FCM": ALGORITHMS["FCM"], "FLICM": ALGORITHMS["FLICM"], "IT2EPFCM": ALGORITHMS["IT2EPFCM"],
    "Ours": it2_epfcm_wli,
    "Ours+ (bilateral)": lambda x, c: it2_epfcm_wli(x, c, filter_name="bilateral", filter_kw=BEST["bilateral"]),
    "FCM+MuGIF": prefiltered("FCM"), "FLICM+MuGIF": prefiltered("FLICM"),
}
LEVELS = [0.0, 0.05, 0.10, 0.15, 0.20, 0.25]
TYPES = {"gaussian": 0.05, "salt_pepper": 0.20, "speckle": 0.20}


def main(n_seeds=3, part="all"):
    rows = []
    cases = ([("mixed", lv) for lv in LEVELS] if part in ("all", "levels") else []) + \
            (list(TYPES.items()) if part in ("all", "types") else [])
    for kind, lv in cases:
        for name in ["S1", "S2", "S3"]:
            for seed in range(n_seeds if lv > 0 else 1):
                img, gt, c, x = make_noisy(name, kind, lv, seed)
                for alg, f in ALGS.items():
                    r = f(x, c)
                    m = metrics.evaluate(r.labels, gt, img)
                    rows.append(dict(noise=kind, level=lv, image=name, seed=seed, algorithm=alg,
                                     time=r.time, **m))
                print(f"{kind} {lv:.2f} {name} s{seed} done", flush=True)
        pd.DataFrame(rows).to_csv(TABLES / f"c2_raw_{part}.csv", index=False)
    if part != "all":
        return
    summarize_all()


def summarize_all():
    df = pd.concat([pd.read_csv(f) for f in sorted(TABLES.glob("c2_raw_*.csv"))], ignore_index=True)
    df.to_csv(TABLES / "c2_raw.csv", index=False)
    mix = df[df.noise == "mixed"]
    lvl = mix.groupby(["level", "algorithm"]).SA.agg(["mean", "std"]).unstack()
    lvl.round(4).to_csv(TABLES / "c2_level_summary.csv")
    typ = df[df.noise != "mixed"].groupby(["noise", "algorithm"]).SA.agg(["mean", "std"]).unstack()
    typ.round(4).to_csv(TABLES / "c2_type_summary.csv")

    # şekil: SA – gürültü seviyesi (görüntüler ve tohumlar üzerinden ortalama ± std)
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    per = mix.groupby(["level", "algorithm", "seed"]).SA.mean().reset_index()
    for alg in per.algorithm.unique():
        g = per[per.algorithm == alg].groupby("level").SA
        mu, sd = g.mean(), g.std().fillna(0)
        ax.errorbar(mu.index * 100, mu.values, yerr=sd.values, marker="o", ms=4, capsize=3, label=alg)
    ax.set_xlabel("Karışık gürültü yoğunluğu (%)"); ax.set_ylabel("SA (S1–S3 ortalaması)")
    ax.grid(alpha=0.3); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(FIGS / "c2_robustness.png", dpi=150); plt.close(fig)
    print(lvl.round(4)); print(typ.round(4))


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="all", choices=["all", "levels", "types", "summary"])
    a = ap.parse_args()
    summarize_all() if a.part == "summary" else main(part=a.part)
