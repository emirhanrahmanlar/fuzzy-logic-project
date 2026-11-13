# Checkpoint 3–5 Özeti

## CP3 — Baseline sistem
- `src/fuzzyseg/` altında MuGIF, 6 karşılaştırma yöntemi ve IT2-EPFCM-WLI (type-1 sürümü dahil) uygulandı. 5 birim testi geçiyor.
- E1 (Tablo 3): S1 ve S2'de Ours makaleye çok yakın (0.9985 / 0.9871; makalede 0.9982 / 0.9849). Yöntem sıralaması üç görüntüde de korundu.
- E2 (Tablo 1): ω ve T2 etkisinin yönü tekrarlandı, ancak büyüklüğü std mertebesinde.

## CP4 — Katkı önerisi
| | Ne değişiyor? | Neden? | Nasıl ölçülüyor? |
|---|---|---|---|
| A | Bileşenler sırayla ekleniyor | Makalede ablation yok | SA/NMI, 5 tohum |
| B | Baseline'lara aynı MuGIF veriliyor; ζ filtresi değiştiriliyor | Karşılaştırma adil değil; MuGIF pahalı | SA ve süre; varyant seçimi ayarlama görüntülerinde |
| C | Gürültü seviyesi %0–25, tekil türler | Makalede tek seviye, tek koşu | SA ortalama ± std, 3 tohum |

## CP5 — Deneysel sonuçlar
- **A:** Kazancın çoğu MuGIF + çekirdek uzaklığından geliyor (0.675 → 0.954). G# ile 0.986'ya çıkıyor. w_X·w_ζ ve ω S3'te düşürüyor, F2'de gerekli. T1 ile T2 aynı doğruluğu veriyor.
- **B:** FCM+MuGIF 0.989 SA ile tam modeli (0.962) 3 kat hızlı geçiyor. Ours+ (bilateral, sızıntısız seçim) 0.993 SA alıyor ve süre %43 kısalıyor.
- **C:** Ours+ %10'a kadar en iyi. %15 ve üzerinde S3'te çöküyor (SA ≈ 0.70). En kararlı yöntemler FCM+MuGIF ve FLICM+MuGIF.
- **E4 (gerçek görüntüler):** Ours ≈ FLICM+MuGIF. Moon'da en düşük EI Ours'ta.

Tüm tablolar: `results/tables/`, şekiller: `results/figures/`, rapor: `report/report.pdf`.
