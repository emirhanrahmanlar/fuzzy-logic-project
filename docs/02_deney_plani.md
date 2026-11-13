# Checkpoint 2 — Uygulama ve Deney Planı

## 1. Geliştirme ortamı
| Öğe | Değer |
|---|---|
| Dil | Python 3.13 (≥3.10 ile uyumlu) |
| Kütüphaneler | NumPy, SciPy (seyrek çözücü, Lambert-W), scikit-image, OpenCV, scikit-learn (NMI), pandas, matplotlib, pytest |
| Donanım | 2 çekirdekli CPU, 8 GB RAM (GPU kullanılmadı) |
| Tekrarlanabilirlik | Tüm gürültüler sabit tohumla (`numpy.random.default_rng(seed)`); FCM başlangıcı deterministik (gri seviye kantilleri) |

## 2. Kod yapısı (`src/fuzzyseg/`)
| Modül | İçerik |
|---|---|
| `noise.py` | Gauss, tuz-biber, speckle, karışık gürültü |
| `synthetic.py` | Sentetik test görüntüleri S1–S3 (test), F1–F2 (ayarlama) |
| `metrics.py` | SA, NMI, Precision, Jaccard, PSNR, EI |
| `filters.py` | MuGIF (dynamic-only, IRLS) + guided, bilateral, NLM, median |
| `typereduction.py` | KM/EKM tip indirgeme (tam geçiş noktası taraması) |
| `baselines.py` | FCM, PFCM, FLICM, IT2FCM, IT2PFCM, IT2EPFCM |
| `proposed.py` | EPFCM-WLI (Type-1) ve IT2-EPFCM-WLI (Ours), bileşen anahtarlarıyla |
| `experiment.py` | Deney yardımcıları (çalıştırma, özet, şekil) |

## 3. Veri
**Sentetik (GT'li):**
- **S1:** 2 sınıf (0/1).
- **S2:** 3 sınıf (0/0.45/1).
- **S3:** 3 sınıf (0/0.35/0.65).

Gri seviyeler makalenin Fig. 3'ündeki orijinal görüntülerden piksel histogramıyla ölçüldü. Şekiller benzer, ancak birebir aynı değil (makalenin görüntüleri yayımlanmadı).

**Ayarlama görüntüleri:** F1 (2 sınıf) ve F2 (4 sınıf), Fig. 1 benzeri. **Yalnızca** parametre seçiminde kullanılır.

**Gerçek görüntüler:** scikit-image örnekleri camera, coins, moon ve Shepp–Logan phantom (GT'li, tıbbi benzeri). Hepsi 256×256'ya ölçeklenir. BSDS500/AID/MR bu ortamdan indirilemedi. Sınırlılık olarak raporlanacak.

## 4. Gürültü modeli (makalede tanımsız — bizim tanımımız)
`mixed(p)`: önce Gauss (var = p), sonra speckle (Var(n) = p, düzgün dağılımlı), en son tuz-biber (yoğunluk p) eklenir. Her adımdan sonra [0,1] aralığına kırpılır. Bu sıra MATLAB `imnoise` davranışını taklit eder.

**Kalibrasyon kanıtı:** S1'de %10 gürültüyle piksel bazlı eşikleme SA = 0.867 veriyor. Makalede uzamsal bilgi kullanmayan IT2FCM için verilen değer 0.865. Bizim IT2FCM uygulamamız 0.872 veriyor.

## 5. "Üyelik fonksiyonları / kural tabanı" karşılığı
Bu çalışma bir bulanık **kümeleme** yöntemidir. Yönergedeki kalemler şöyle karşılanır:
- **Üyelik fonksiyonu:** FCM üyeliği (Eq. 43–44), yani mesafe tabanlı ve parametrik ($m$). Type-2'de FOU, $m_1=2$ ile $m_2=3$ arasında oluşur.
- **Kural tabanı ve çıkarım:** Açık bir kural tabanı yoktur. "Komşular k kümesine aitse merkez piksel de k'ya yakındır" bilgisi G# faktörü ile, "piksel gürültülüyse filtrelenmiş görüntüye güven" bilgisi α/β ile **örtük kurallar** olarak kodlanır.
- **Durulaştırma (defuzzification):** EKM tip indirgeme → φ orta noktası → maksimum üyelik (argmax).

## 6. Parametreler
| Parametre | Değer | Kaynak |
|---|---|---|
| $m_1,\theta_1 / m_2,\theta_2$ | 2 / 3 | makale §4.6 |
| $C_F, C_P$ | 0.6, 0.4 | makale §4.6 |
| $a$, $K$ | 0.09, 1 | makale |
| pencere $s_w$ | 3×3 | bizim seçimimiz (FLICM standardı) |
| $\sigma_1,\sigma_2$ | veri güdümlü: std(\|x − x̄\|) | KWFLICM kuralı |
| $h$ | 1.5 | pilot (ayarlama görüntüleri) |
| $w_X, w_\zeta$ yorumu | `sum01`: komşulukla sınırlı Eq. (20), [0,1] ölçeği | pilot |
| MuGIF $\lambda=\delta_t/\sigma_t$, $\epsilon$, iterasyon | 0.1, 0.1, 10 | ayarlama (PSNR) |
| $\varepsilon$, $t_{max}$ | $10^{-5}$, 100 (baseline'larda 300) | — |
| Baseline parametreleri | FCM/FLICM $m=2$; PFCM $a=0.6, b=0.4, \eta=2$; IT2 yöntemlerinde $m_1=2, m_2=3$ ($\theta$ aynı) | adil karşılaştırma için Ours ile aynı |

**Sızıntı önleme:** Tüm ayarlamalar F1/F2 görüntüleri ve 100–101 tohumlarıyla yapıldı. Test deneylerinde S1–S3 ve 0–4 tohumları kullanılıyor.

## 7. Deneyler
| Kod | Amaç | Düzen | Betik |
|---|---|---|---|
| Pilot | belirtilmemiş parametreler | F1/F2, %10, tohum 100–101 | `experiments/pilot/pilot_params.py` |
| **E1** | Tablo 3 reprodüksiyonu | S1–S3, %10, 5 tohum, 7 yöntem | `experiments/baseline/e1_synthetic_table3.py` |
| **E2** | Tablo 1 (ω, T1 ve T2) | F1, F2, S3, %5, 5 tohum | `experiments/baseline/e2_omega_table1.py` |
| **E4** | Gerçek görüntüler | camera/coins/moon/phantom, 3 tohum | `experiments/baseline/e4_real_images.py` |
| Ayar | filtre parametreleri (adil) | F1/F2, PSNR ölçütü | `experiments/proposed/tune_filters.py` |
| **C1** | Katkı A + B | S1–S3, %10, 5 tohum | `experiments/proposed/c1_filter_ablation.py` |
| **C2** | Katkı C (robustluk) | %0–25 + tekil türler, 3 tohum | `experiments/proposed/c2_robustness.py` |

## 8. Başarı ölçütleri
- **Reprodüksiyon:** S1–S3'te yöntem sıralamasının makaleyle tutarlı olması ve Ours'un SA farkının makaleye göre küçük kalması.
- **Katkı:** Yöntemler arasındaki SA/NMI farkının tohumlar arası std'den büyük olması. Hesaplama süresi de ayrıca raporlanır. Performans artışı zorunlu değildir; sonuç ne çıkarsa çıksın nedenleriyle tartışılır.
