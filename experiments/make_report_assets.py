"""Rapor ve sunum için tablo (LaTeX) ve grafikleri ham deney CSV'lerinden üretir.

Çalıştırma (tüm deneyler bittikten sonra):  python experiments/make_report_assets.py
Çıktılar: results/tables/tex/*.tex, results/figures/fig_*.png
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
T, F = ROOT / "results/tables", ROOT / "results/figures"
TEX = T / "tex"; TEX.mkdir(parents=True, exist_ok=True)

# Kategorik palet (sabit sıra, doğrulandı: CVD ΔE ≥ 9.1). Renk varlığı izler, sırayı değil.
PAL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6"]
COLOR = {"FCM": PAL[0], "FLICM": PAL[1], "IT2EPFCM": PAL[2], "Ours": PAL[3], "Ours+ (bilateral)": PAL[4],
         "FCM+MuGIF": PAL[5], "FLICM+MuGIF": PAL[6]}
MARK = {"FCM": "o", "FLICM": "s", "IT2EPFCM": "^", "Ours": "D", "Ours+ (bilateral)": "P",
        "FCM+MuGIF": "v", "FLICM+MuGIF": "X"}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "lines.linewidth": 2})


def ms(mean, std, d=4):
    return f"{mean:.{d}f} $\\pm$ {std:.{d}f}"


def write(name, body):
    (TEX / name).write_text(body, encoding="utf-8")
    print("yazıldı:", name)


# ------------------------------------------------------------------ E1
def e1():
    raw = pd.read_csv(T / "e1_raw.csv")
    comp = pd.read_csv(T / "e1_vs_paper.csv")
    algs = ["PFCM", "FLICM", "IT2FCM", "IT2PFCM", "IT2EPFCM", "Ours"]
    g = raw.groupby(["image", "algorithm"])
    lines = [r"\begin{tabular}{ll" + "r" * len(algs) + "}", r"\toprule",
             "Görüntü & Metrik & " + " & ".join(algs) + r" \\", r"\midrule"]
    for img in ["S1", "S2", "S3"]:
        for met in ["SA", "NMI"]:
            ours = [f"{g.get_group((img, a))[met].mean():.4f}" for a in algs]
            pap = [f"({comp[(comp.image == img) & (comp.metric == met) & (comp.algorithm == a)].paper.iloc[0]:.4f})"
                   for a in algs]
            lines.append(f"{img} & {met} (biz) & " + " & ".join(ours) + r" \\")
            lines.append(f" & {met} (makale) & " + " & ".join(pap) + r" \\")
        lines.append(r"\midrule" if img != "S3" else r"\bottomrule")
    lines.append(r"\end{tabular}")
    write("e1_table3.tex", "\n".join(lines))
    # Ours ayrıntı: ortalama ± std
    rows = [r"\begin{tabular}{lrrrrr}", r"\toprule", r"Görüntü & SA & NMI & Precision & Jaccard & Süre (s) \\",
            r"\midrule"]
    for img in ["S1", "S2", "S3"]:
        d = g.get_group((img, "Ours"))
        rows.append(f"{img} & " + " & ".join(ms(d[m].mean(), d[m].std()) for m in ["SA", "NMI", "Precision", "Jaccard"])
                    + f" & {d.time.mean():.2f} \\\\")
    rows += [r"\bottomrule", r"\end{tabular}"]
    write("e1_ours_detail.tex", "\n".join(rows))


# ------------------------------------------------------------------ E2
def e2():
    raw = pd.read_csv(T / "e2_raw.csv")
    cfgs = ["(c) T1, ω=1", "(d) T1, ω", "(e) T2, ω=1", "(f) T2, ω"]
    lab = {"(c) T1, ω=1": r"(c) T1, $\omega{=}1$", "(d) T1, ω": r"(d) T1, $\omega$",
           "(e) T2, ω=1": r"(e) T2, $\omega{=}1$", "(f) T2, ω": r"(f) T2, $\omega$"}
    lines = [r"\begin{tabular}{lrrrrrr}", r"\toprule",
             r"Yapılandırma & F1 SA & F1 NMI & F2 SA & F2 NMI & S3 SA & S3 NMI \\", r"\midrule"]
    for c in cfgs:
        cells = []
        for img in ["F1", "F2", "S3"]:
            d = raw[(raw.config == c) & (raw.image == img)]
            cells += [ms(d.SA.mean(), d.SA.std()), ms(d.NMI.mean(), d.NMI.std())]
        lines.append(lab[c] + " & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("e2_omega.tex", "\n".join(lines))


# ------------------------------------------------------------------ C1
LABELS = {"A1 +D#(MuGIF)": r"A1 +$D^{\#}$ (MuGIF)", "A2 +G (w=1)": r"A2 +$G^{\#}$ ($w{=}1$)",
          "A3 +w_X w_ζ": r"A3 +$w_X w_\zeta$", "A4 +ω (=Ours)": r"A4 +$\omega$ (=Ours)",
          "Ours (filtresiz)": "Ours (filtresiz, $\\zeta=x$)"}


def c1():
    raw = pd.read_csv(T / "c1_raw.csv")

    def table(group, order, name):
        lines = [r"\begin{tabular}{lrrrrr}", r"\toprule",
                 r"Yapılandırma & S1 SA & S2 SA & S3 SA & Ort. SA & Süre (s) \\", r"\midrule"]
        for cfg in order:
            d = raw[(raw.group == group) & (raw.config == cfg)]
            per = [d[d.image == i].SA for i in ["S1", "S2", "S3"]]
            esc = LABELS.get(cfg, cfg)
            lines.append(f"{esc} & " + " & ".join(ms(p.mean(), p.std()) for p in per)
                         + f" & {d.SA.mean():.4f} & {d.time.mean():.2f} \\\\")
        lines += [r"\bottomrule", r"\end{tabular}"]
        write(name, "\n".join(lines))
        return order

    table("A", ["A0 IT2EPFCM", "A1 +D#(MuGIF)", "A2 +G (w=1)", "A3 +w_X w_ζ", "A4 +ω (=Ours)", "A5 Ours-T1"],
          "c1_ablation.tex")
    table("B1", ["Ours (MuGIF)", "Ours (guided)", "Ours (bilateral)", "Ours (NLM)", "Ours (median)", "Ours (filtresiz)"],
          "c1_filters.tex")
    table("B2", ["FCM", "FCM+MuGIF", "FLICM", "FLICM+MuGIF", "IT2PFCM+MuGIF", "IT2EPFCM+MuGIF"], "c1_fair.tex")

    # Şekil: ablation zinciri (ortalama SA, görüntü bazında noktalar)
    chain = ["A0 IT2EPFCM", "A1 +D#(MuGIF)", "A2 +G (w=1)", "A3 +w_X w_ζ", "A4 +ω (=Ours)"]
    labels = ["A0\nIT2EPFCM", "A1\n+$D^{\\#}$ (MuGIF)", "A2\n+$G^{\\#}$ ($w$=1)", "A3\n+$w_X w_\\zeta$", "A4\n+$\\omega$ (=Ours)"]
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    for i, img in enumerate(["S1", "S2", "S3"]):
        y = [raw[(raw.config == c) & (raw.image == img)].SA.mean() for c in chain]
        ax.plot(range(5), y, marker=["o", "s", "^"][i], ms=6, color=PAL[i], label=img)
    ax.set_xticks(range(5)); ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("SA (5 tohum ortalaması)"); ax.set_ylim(0.5, 1.01)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout(); fig.savefig(F / "fig_ablation.png", dpi=200); plt.close(fig)

    # Şekil: doğruluk–süre
    pts = {"FCM": "FCM", "FLICM": "FLICM", "IT2EPFCM": "A0 IT2EPFCM", "Ours": "Ours (MuGIF)",
           "Ours+ (bilateral)": "Ours (bilateral)", "FCM+MuGIF": "FCM+MuGIF", "FLICM+MuGIF": "FLICM+MuGIF"}
    OFFS = {"FCM+MuGIF": (-8, 4, "right"), "FLICM+MuGIF": (-8, -10, "right"), "Ours+ (bilateral)": (0, 8, "center"),
            "Ours": (8, -3, "left")}
    fig, ax = plt.subplots(figsize=(6.0, 3.6))
    for name, cfg in pts.items():
        d = raw[raw.config == cfg]
        x, y = d.time.mean(), d.SA.mean()
        ax.scatter(x, y, s=70, color=COLOR[name], marker=MARK[name], edgecolor="white", linewidth=1.5, zorder=3)
        dx, dy, ha = OFFS.get(name, (6, -3, "left"))
        ax.annotate(name, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=8, color=INK, ha=ha)
    ax.set_ylim(0.65, 1.012); ax.set_xscale("log"); ax.set_xlabel("Ortalama süre (s, log ölçek)"); ax.set_ylabel("Ortalama SA (S1–S3)")
    fig.tight_layout(); fig.savefig(F / "fig_sa_vs_time.png", dpi=200); plt.close(fig)
    print("şekiller: fig_ablation.png, fig_sa_vs_time.png")


# ------------------------------------------------------------------ E4
def e4():
    raw = pd.read_csv(T / "e4_raw.csv")
    algs = ["FCM", "FLICM", "IT2PFCM", "IT2EPFCM", "Ours", "FLICM+MuGIF", "Ours (median)"]
    lines = [r"\begin{tabular}{l" + "r" * len(algs) + "}", r"\toprule",
             "Görüntü / metrik & " + " & ".join(algs) + r" \\", r"\midrule"]
    for img in ["camera", "coins", "moon", "phantom"]:
        mets = ["PSNR", "EI"] + (["SA"] if img == "phantom" else [])
        for m in mets:
            vals = [raw[(raw.image == img) & (raw.algorithm == a)][m].mean() for a in algs]
            best = max(vals) if m in ("PSNR", "SA") else min(vals)
            d = 2 if m == "PSNR" else 3
            cells = [(f"\\textbf{{{v:.{d}f}}}" if v == best else f"{v:.{d}f}") for v in vals]
            lines.append(f"{img} {m} & " + " & ".join(cells) + r" \\")
    t = [raw[raw.algorithm == a].time.mean() for a in algs]
    lines += [r"\midrule", "Ort. süre (s) & " + " & ".join(f"{v:.2f}" for v in t) + r" \\", r"\bottomrule",
              r"\end{tabular}"]
    write("e4_real.tex", "\n".join(lines))


# ------------------------------------------------------------------ C2
def c2():
    p = T / "c2_raw.csv"
    if not p.exists():
        print("c2_raw.csv yok — atlandı"); return
    raw = pd.read_csv(p)
    mix = raw[raw.noise == "mixed"]
    algs = ["FCM", "FLICM", "IT2EPFCM", "FCM+MuGIF", "FLICM+MuGIF", "Ours", "Ours+ (bilateral)"]
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    per = mix.groupby(["level", "algorithm", "seed"]).SA.mean().reset_index()
    for a in algs:
        g = per[per.algorithm == a].groupby("level").SA
        mu, sd = g.mean(), g.std().fillna(0)
        ax.errorbar(mu.index * 100, mu.values, yerr=sd.values, marker=MARK[a], ms=5, capsize=2,
                    color=COLOR[a], label=a, linewidth=1.6)
    ax.set_xlabel("Karışık gürültü yoğunluğu (%)"); ax.set_ylabel("SA (S1–S3 ortalaması)")
    ax.legend(frameon=False, fontsize=7.5, ncol=2, loc="lower left")
    fig.tight_layout(); fig.savefig(F / "fig_robustness.png", dpi=200); plt.close(fig)

    lv = mix.groupby(["algorithm", "level"]).SA.mean().unstack()
    levels = list(lv.columns)
    lines = [r"\begin{tabular}{l" + "r" * len(levels) + "}", r"\toprule",
             "Yöntem & " + " & ".join(f"\\%{int(round(l * 100))}" for l in levels) + r" \\", r"\midrule"]
    for a in algs:
        lines.append(a + " & " + " & ".join(f"{lv.loc[a, l]:.4f}" for l in levels) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("c2_levels.tex", "\n".join(lines))

    ty = raw[raw.noise != "mixed"].groupby(["algorithm", "noise"]).SA.mean().unstack()
    cols = ["gaussian", "salt_pepper", "speckle"]
    names = {"gaussian": "Gauss (var 0.05)", "salt_pepper": "Tuz-biber (\\%20)", "speckle": "Speckle (var 0.2)"}
    lines = [r"\begin{tabular}{lrrr}", r"\toprule", "Yöntem & " + " & ".join(names[c] for c in cols) + r" \\",
             r"\midrule"]
    for a in algs:
        lines.append(a + " & " + " & ".join(f"{ty.loc[a, c]:.4f}" for c in cols) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("c2_types.tex", "\n".join(lines))


if __name__ == "__main__":
    for f in (e1, e2, c1, e4, c2):
        f()
    sys.exit(0)
