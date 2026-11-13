# IT2-EPFCM-WLI: Interval Type-2 Enhanced Possibilistic Fuzzy C-Means for Noisy Image Segmentation — Reproduction & Extension

> Bulanık Mantık Dersi Dönem Projesi: referans makalenin incelenmesi, yeniden gerçekleştirilmesi, özgün katkı, deneysel değerlendirme, rapor ve sunum.

**Raporlar:** [`report/report.pdf`](report/report.pdf) · **Sunum:** [`presentation/presentation.pdf`](presentation/presentation.pdf) · **Çalışma notları:** [`docs/`](docs/)

## Project Title
Gürültülü Görüntü Bölütlemede Interval Type-2 Geliştirilmiş Olabilirlikçi Bulanık C-Ortalamalar: Yeniden Gerçekleştirme, Bileşen Analizi ve Ön-Filtre Tabanlı Geliştirme

## Student Information
- **Ad Soyad:** Emirhan Rahmanlar
- **Öğrenci No:** _(doldurulacak)_
- **Ders:** Bulanık Mantık — Dönem Projesi

## Original Paper
C. Huang, H. Lei, Y. Chen, J. Cai, X. Qin, J. Peng, L. Zhou, and L. Zheng, "Interval type-2 enhanced possibilistic fuzzy C-means noisy image segmentation algorithm amalgamating weighted local information," *Engineering Applications of Artificial Intelligence*, vol. 137, Art. no. 109135, 2024, doi: [10.1016/j.engappai.2024.109135](https://doi.org/10.1016/j.engappai.2024.109135). Preprint: SSRN 4716296.

Yazarlara ait resmi bir kod yoktur. Bu depodaki tüm kod sıfırdan yazılmıştır (bkz. [Code Provenance](#code-provenance)).

## Problem Description
Gri seviye görüntüler, karışık gürültü (Gauss + speckle + tuz-biber) altında $c$ sınıfa bölütlenmek isteniyor. Klasik FCM uzamsal bağlamı kullanmadığından gürültüye çok duyarlıdır. Referans makale bu sorunu üç fikri birleştirerek çözmeyi önerir:
1. Kenar koruyan **MuGIF** filtresiyle elde edilen görüntü $\zeta$,
2. FLICM tarzı **ağırlıklı yerel bilgi faktörü** $G^{\#}$,
3. **Interval type-2 olabilirlikçi** FCM.

## Method
| Bileşen | Açıklama | Makale denklemi |
|---|---|---|
| MuGIF (dynamic-only) | $\min_I 2\delta\sum\log\lvert\nabla I\rvert+\sigma\lVert I-I_0\rVert^2$, IRLS + seyrek çözücü | (3) |
| Uyarlanır ağırlıklar | $\Delta x'=h\,e^{\lvert x-\zeta\rvert}$, $\alpha=1/\Delta x'$, $\beta=\Delta x'$ | (23)–(25) |
| Non-Euclidean uzaklık | $D^{\#}=\alpha(1-K(x,v))+\beta(1-K(\zeta,v))$, Gauss çekirdeği | (22) altı |
| Yerel bilgi faktörü | $G^{\#}=\sum_{r\in N_j}\frac{w_Xw_\zeta}{1+sd}(1-u)^m(1-\tau)^\theta D^{\#}$ | (20)–(22), (45)–(46) |
| Tipiklik | Lambert-W kapalı formu, $\omega$ yerel üyelik ağırlığı | (34), (41)–(42), (47)–(48) |
| IT2 + tip indirgeme | $m_1,m_2,\theta_1,\theta_2$ → $[\underline\varphi,\overline\varphi]$ → EKM → orta nokta → argmax | (43)–(54) |

## Fuzzy System Architecture
```
Gürültülü X ─┬─► MuGIF ─► ζ ─► |X−ζ| ─► α, β (sabit)
             ├─► w_X, w_ζ (sabit)
             └─► FCM başlangıcı ─► V⁰, U⁰, γ_k
      ┌──────────────── iterasyon ────────────────┐
      │ D# → G#,1 / G#,2 → [u_, ū] → ω → [τ_, τ̄]   │
      │ → [φ_, φ̄] → EKM → v = (v_ + v̄)/2           │
      └────────────── ‖Δv‖ < ε ? ──────────────────┘
                        └─► φ = (φ_+φ̄)/2 → argmax → segmentasyon
```
| Bulanık mantık kavramı | Bu projedeki karşılığı |
|---|---|
| Membership function | FCM üyeliği $u_{kj}$ (mesafe tabanlı, parametre $m$) |
| Type-2 / FOU | $m_1=2$ ile $m_2=3$ arasındaki üyelik aralığı $[\underline u,\overline u]$ |
| Possibility | Tipiklik $\tau_{kj}$ (Lambert-W) |
| Rule base / inference | Örtük kurallar: komşuluk ($G^{\#}$) ve "gürültülüyse filtreye güven" ($\alpha,\beta$) |
| Type reduction / defuzzification | EKM → orta nokta → maksimum üyelik |

## Dataset
- **Sentetik (GT'li, `src/fuzzyseg/synthetic.py`):**
  - S1: 2 sınıf
  - S2: 3 sınıf
  - S3: 3 sınıf

  Görüntüler 256×256 boyutundadır ve kodla üretilir; harici veri gerekmez. Gri seviyeler makalenin Fig. 3'ünden ölçülmüştür. Makalenin görüntüleri yayımlanmadığından birebir aynı değildir.
- **Ayarlama görüntüleri:** F1 ve F2. Yalnızca parametre seçiminde kullanılır; test deneylerinde kullanılmaz.
- **Gerçek görüntüler:** scikit-image ile gelen `camera`, `coins`, `moon` ve Shepp–Logan phantom (GT'li). Bunlar paketle birlikte gelir, ayrıca indirme gerekmez.
- **Gürültü (`src/fuzzyseg/noise.py`):** `mixed(p)` = Gauss(var p) → speckle(var p) → tuz-biber(p). MATLAB `imnoise` davranışı taklit edilmiştir. Kalibrasyon: S1'de piksel bazlı SA 0.867, makalede uzamsal bilgisiz IT2FCM için 0.865.

## Installation
```bash
git clone <repo-url>
cd fuzzy-logic-project
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Requirements
Python ≥ 3.10. Test edilen sürümler: Python 3.13, NumPy 2.5, SciPy 1.18, scikit-image 0.26, OpenCV 5.0, scikit-learn 1.9, pandas 3.0, matplotlib 3.11. Raporu ve sunumu derlemek için ayrıca XeLaTeX (TeX Live) gerekir.

## How to Run
```bash
python -m pytest -q                                   # 5 birim testi (türetme doğrulamaları dahil)
python demo.py                                        # canlı demo: S2, %10 karışık gürültü
python demo.py --image S3 --level 0.2 --algs FCM FLICM Ours "Ours (bilateral)"
python demo.py --file benim.png --c 3                 # kendi görüntünüz
```
Tüm deneyleri sırayla yeniden üretmek için (2 çekirdekli CPU'da toplam ≈ 1.5–2 saat):
```bash
python experiments/pilot/pilot_params.py              # makalede verilmeyen parametreler (ayarlama görüntüleri)
python experiments/proposed/tune_filters.py           # filtre parametreleri (aynı protokol)
python experiments/baseline/e1_synthetic_table3.py    # E1: Tablo 3
python experiments/baseline/e2_omega_table1.py        # E2: Tablo 1
python experiments/baseline/e4_real_images.py         # E4: gerçek görüntüler
python experiments/proposed/c1_filter_ablation.py     # Katkı A + B
python experiments/proposed/select_variant.py         # Ours+ seçimi (sızıntısız)
python experiments/proposed/c2_robustness.py          # Katkı C
python experiments/make_report_assets.py              # LaTeX tabloları + şekiller
cd report && xelatex report.tex && xelatex report.tex
cd ../presentation && xelatex presentation.tex && xelatex presentation.tex
```

## Reproduction Experiments
**E1 — makale Tablo 3** (%10 karışık gürültü, 5 tohum ortalaması; parantez içi değerler makaleden):

| Görüntü | FLICM | IT2FCM | IT2PFCM | IT2EPFCM | **Ours** |
|---|---|---|---|---|---|
| S1 SA | 0.9959 (0.9969) | 0.8723 (0.8653) | 0.8604 (0.8542) | 0.8645 (0.8537) | **0.9985 (0.9982)** |
| S2 SA | 0.8715 (0.9216) | 0.6007 (0.7285) | 0.5938 (0.7408) | 0.5934 (0.7402) | **0.9871 (0.9849)** |
| S3 SA | 0.7561 (0.9768) | 0.5610 (0.7919) | 0.5655 (0.8044) | 0.5658 (0.8048) | **0.9011 (0.9956)** |

- S1 ve S2'de makaleye çok yakın sonuçlar elde edildi. Yöntem sıralaması üç görüntüde de makaleyle aynı.
- S3'te uzamsal bilgi kullanmayan yöntemler bile makaledekinden yaklaşık 0.23 düşük SA alıyor. Bu, bizim S3 görüntümüzün aynı gürültü altında daha zor olduğunu gösteriyor.
- **E2 (Tablo 1):** $\omega$ ve Type-2'nin etkisi yön olarak tekrarlanıyor (F1'de NMI 0.9925 → 0.9981), ancak F2 ve S3'te farklar tohumlar arası std mertebesinde.
- Ayrıntılar: `results/tables/e1_*.csv`, `e2_*.csv`, `results/figures/e1_segmentations.png`.

## Proposed Extension
Makalede **yalnızca önerilen yöntem** MuGIF ön-filtresini kullanıyor, bileşen katkıları ise ölçülmemiş. Bu iki eksikten üç katkı türetildi:
1. **A — Bileşen ablation:** IT2EPFCM'den başlanarak sırayla $D^{\#}$, $G^{\#}$, $w_Xw_\zeta$ ve $\omega$ eklendi. Tam modelin type-1 sürümüyle de karşılaştırıldı.
2. **B — Adil karşılaştırma ve filtre değişimi:** Karşılaştırma yöntemlerine aynı MuGIF çıktısı verildi. Önerilen modelde MuGIF yerine guided, bilateral, NLM ve medyan filtreler denendi. Varyant seçimi test verisine bakılmadan, ayarlama görüntülerinde yapıldı. Kazanan **Ours+ = bilateral filtreli tam model** oldu.
3. **C — Robustluk:** %0–25 karışık gürültü ve tekil gürültü türleri, 3 tohum.

## Experimental Results
| Yapılandırma (S1–S3 ortalaması, 5 tohum) | Ort. SA | Süre (s) |
|---|---|---|
| IT2EPFCM (A0) | 0.6745 | 3.44 |
| + $D^{\#}$ (MuGIF) (A1) | 0.9544 | 4.95 |
| + $G^{\#}$, $w=1$ (A2) | 0.9863 | 4.89 |
| Ours (makaledeki tam model) | 0.9622 | 8.32 |
| FCM + MuGIF (adil karşılaştırma) | 0.9885 | 2.86 |
| FLICM + MuGIF | 0.9835 | 2.91 |
| **Ours+ (bilateral)** | **0.9930** | **4.73** |

**Ana bulgular:**
- Kazancın büyük kısmı MuGIF + çekirdek uzaklığından geliyor (0.675 → 0.954).
- MuGIF verilen klasik FCM, tam modeli üç kat daha kısa sürede yakalıyor.
- $w_Xw_\zeta$ ve $\omega$ S3'te aşırı düzleştirme yapıyor, 4 sınıflı F2'de ise gerekli. Yani etkileri veriye bağlı.
- Type-1 ile Type-2 aynı doğruluğu veriyor.
- Ours+ %10 gürültüde ortalama SA'yı 0.962'den 0.993'e çıkarıyor ve süreyi %43 azaltıyor.
- **Robustluk (C):** Ours+ %15 ve üzeri gürültüde, gri seviyeleri yakın S3'te çöküyor (SA ≈ 0.70); S1 ve S2'de ise en iyi kalıyor. Tüm seviyelerde en kararlı yöntemler FCM+MuGIF (%25'te 0.945) ve FLICM+MuGIF (0.955).

Robustluk sonuçları: `results/figures/fig_robustness.png` ve `results/tables/c2_*.csv`. Gerçek görüntüler: `results/figures/e4_real.png`.

## Limitations
- Sentetik görüntüler makaledekilerle birebir aynı değil. BSDS500/AID/MR yerine scikit-image görüntüleri kullanıldı.
- Makalede verilmeyen parametreler ($\sigma$, $h$, pencere, MuGIF ayarları) ve gürültü tanımı bizim kararlarımızdır. Gerekçeleri `docs/01_makale_analizi.md` §5'te verilmiştir.
- DSFCM_N, FSC_LNML ve IT2PFCM_SCFWCW uygulanmadı. IT2EPFCM, referans makalenin formalizmiyle gerçekleştirildi.
- PSNR tanımı makaleden farklıdır, mutlak değerler karşılaştırılamaz.
- Ours+'ın filtre parametreleri yalnızca %10 gürültüde ayarlandı; yüksek gürültüde genelleme zayıf.
- 3–5 tohum kullanıldı, istatistiksel anlamlılık testi yapılmadı. Süreler tek bir makineye özgüdür.

## Repository Structure
```
fuzzy-logic-project/
├── src/fuzzyseg/        # noise, synthetic, metrics, filters (MuGIF…), typereduction (KM/EKM),
│                        # baselines (FCM, PFCM, FLICM, IT2FCM, IT2PFCM, IT2EPFCM), proposed (Ours)
├── experiments/
│   ├── pilot/           # makalede verilmeyen parametrelerin seçimi
│   ├── baseline/        # E1, E2, E4 reprodüksiyon deneyleri
│   └── proposed/        # filtre ayarı, C1 (A+B), varyant seçimi, C2 (robustluk)
├── data/paper_results/  # makaleden aktarılan karşılaştırma değerleri
├── results/tables/      # ham CSV'ler + LaTeX tabloları (tex/)
├── results/figures/     # tüm şekiller
├── docs/                # CP1 makale analizi, CP2 deney planı
├── tests/               # birim testleri
├── report/              # report.tex → report.pdf
├── presentation/        # presentation.tex → presentation.pdf
├── references/          # doğrulanmış IEEE kaynakça
└── demo.py              # canlı demo
```

## Code Provenance
- Tüm algoritmalar ve deney betikleri bu proje kapsamında sıfırdan yazılmıştır. Dış kaynaklı kod kopyalanmamıştır.
- Kullanılan kütüphane fonksiyonları: `scipy.special.lambertw`, `scipy.sparse.linalg.spsolve` (MuGIF), `cv2.bilateralFilter`, `skimage.restoration.denoise_nl_means`, `scipy.ndimage.median_filter`, `sklearn.metrics.normalized_mutual_info_score`.
- Üretken yapay zekâ kullanımı raporun "Generative AI Usage Disclosure" bölümünde açıklanmıştır.

## References
Doğrulanmış IEEE kaynakçası: [`references/README.md`](references/README.md).
