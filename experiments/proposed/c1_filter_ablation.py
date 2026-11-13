"""Özgün katkı — A (bileşen ablation) ve B (ön-filtre değişimi + adil karşılaştırma).

Ortak düzen (E1 ile aynı): S1–S3, %10 karışık gürültü, tohumlar 0–4.

B1  Ours içinde ζ üreten filtre değiştirilir: MuGIF | guided | bilateral | NLM | median | none
    (tüm filtreler aynı protokolle ayarlandı: tune_filters.py)
B2  Adil karşılaştırma: baseline'lara da AYNI MuGIF çıktısı girdi olarak verilir
    ("+MuGIF" sonekli). Soru: Ours'un kazancının ne kadarı yalnızca ön-filtreden geliyor?
A   Bileşen zinciri (her adım bir öncekine bir bileşen ekler):
    A0 IT2EPFCM → A1 +D#(MuGIF, çekirdek) → A2 +G (w=1) → A3 +w_X w_ζ → A4 +ω (=Ours)
    A5 Ours'un Type-1 sürümü (aynı bileşenler, tek bulanıklaştırıcı)

Çıktılar: results/tables/c1_raw.csv, c1_summary.csv, results/figures/c1_*.png
"""
import json
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from fuzzyseg import filters, metrics  # noqa: E402
from fuzzyseg.baselines import ALGORITHMS  # noqa: E402
from fuzzyseg.experiment import (FIGS, TABLES, fmt_mean_std, make_noisy, save_grid,  # noqa: E402
                                 seg_to_gray, summarize)
from fuzzyseg.proposed import epfcm_wli, it2_epfcm_wli  # noqa: E402

BEST = json.loads((TABLES / "filter_best_params.json").read_text())


def ours_with(filter_name, **kw):
    fkw = BEST.get(filter_name) if filter_name != "none" else None
    return lambda x, c: it2_epfcm_wli(x, c, filter_name=filter_name, filter_kw=fkw, **kw)


def prefiltered(alg_name):
    """Baseline'ı MuGIF ile ön-filtrelenmiş görüntüde çalıştırır (filtre süresi dahil)."""
    def run(x, c):
        t0 = time.perf_counter()
        z = filters.apply(x, "mugif", **BEST["mugif"])
        tf = time.perf_counter() - t0
        r = ALGORITHMS[alg_name](z, c)
        r.time += tf
        return r
    return run


CONFIGS = {
    # --- B1: filtre değişimi
    "Ours (MuGIF)": ("B1", ours_with("mugif")),
    "Ours (guided)": ("B1", ours_with("guided")),
    "Ours (bilateral)": ("B1", ours_with("bilateral")),
    "Ours (NLM)": ("B1", ours_with("nlm")),
    "Ours (median)": ("B1", ours_with("median")),
    "Ours (filtresiz)": ("B1", ours_with("none")),
    # --- B2: adil ön-filtreleme
    "FCM": ("B2", ALGORITHMS["FCM"]),
    "FCM+MuGIF": ("B2", prefiltered("FCM")),
    "FLICM": ("B2", ALGORITHMS["FLICM"]),
    "FLICM+MuGIF": ("B2", prefiltered("FLICM")),
    "IT2PFCM+MuGIF": ("B2", prefiltered("IT2PFCM")),
    "IT2EPFCM+MuGIF": ("B2", prefiltered("IT2EPFCM")),
    # --- A: bileşen zinciri
    "A0 IT2EPFCM": ("A", ALGORITHMS["IT2EPFCM"]),
    "A1 +D#(MuGIF)": ("A", ours_with("mugif", use_G=False, use_omega=False)),
    "A2 +G (w=1)": ("A", ours_with("mugif", use_omega=False, w_mode="none")),
    "A3 +w_X w_ζ": ("A", ours_with("mugif", use_omega=False)),
    "A5 Ours-T1": ("A", lambda x, c: epfcm_wli(x, c, filter_kw=BEST["mugif"])),
}
# A4 (= Ours) satırı "Ours (MuGIF)" ile aynıdır; özetlerde kopyalanır.


def main(n_seeds=5):
    rows, grid = [], {}
    for name in ["S1", "S2", "S3"]:
        for seed in range(n_seeds):
            img, gt, c, x = make_noisy(name, "mixed", 0.10, seed)
            for cfg, (group, f) in CONFIGS.items():
                r = f(x, c)
                m = metrics.evaluate(r.labels, gt, img)
                rows.append(dict(image=name, seed=seed, group=group, config=cfg, time=r.time,
                                 iters=r.n_iter, **m))
                if seed == 0:
                    grid.setdefault(name, {"Orijinal": img, "Gürültülü": x})[cfg] = seg_to_gray(r.labels, c)
                print(f"{name} s{seed} {cfg:18s} SA={m['SA']:.4f} t={r.time:.1f}s", flush=True)
    df = pd.DataFrame(rows)
    a4 = df[df.config == "Ours (MuGIF)"].copy(); a4["group"] = "A"; a4["config"] = "A4 +ω (=Ours)"
    df = pd.concat([df, a4], ignore_index=True)
    df.to_csv(TABLES / "c1_raw.csv", index=False)
    mean, std = summarize(df, ["group", "config", "image"])
    fmt_mean_std(mean, std).to_csv(TABLES / "c1_summary.csv")
    # ortalama (3 görüntü üzerinden)
    overall = df.groupby(["group", "config"])[["SA", "NMI", "Jaccard", "PSNR", "time"]].mean()
    overall.round(4).to_csv(TABLES / "c1_overall.csv")
    for group, cols in [("B1", [k for k, v in CONFIGS.items() if v[0] == "B1"]),
                        ("B2", [k for k, v in CONFIGS.items() if v[0] == "B2"] + ["Ours (MuGIF)"])]:
        save_grid([[g["Orijinal"], g["Gürültülü"]] + [g[k] for k in cols] for g in grid.values()],
                  ["Orijinal", "Gürültülü"] + cols, FIGS / f"c1_{group}.png", row_titles=list(grid))
    print(overall.round(4))


if __name__ == "__main__":
    main()
