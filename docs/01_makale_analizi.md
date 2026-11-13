# Checkpoint 1 — Referans Makale ve Problem Analizi

**Makale:** C. Huang, H. Lei, Y. Chen, J. Cai, X. Qin, J. Peng, L. Zhou, L. Zheng, "Interval Type-2 Enhanced Possibilistic Fuzzy C-Means Noisy Image Segmentation Algorithm Amalgamating Weighted Local Information," *Engineering Applications of Artificial Intelligence*, vol. 137, 109135, 2024. doi: 10.1016/j.engappai.2024.109135

**İncelenen sürüm:** SSRN preprint (doi: 10.2139/ssrn.4716296, 26 sayfa). Yayımlanan sürümle küçük farklar olabilir. Denklem numaraları preprint'e göredir.

**Resmi kod:** Makalede kod bağlantısı yok. Bu projedeki tüm uygulama sıfırdan yazılacaktır.

Bu dokümanda makaleye ait kısaltma olarak **IT2-EPFCM-WLI** kullanılır (makale "Ours" diyor).

---

## 1. Problem ve Motivasyon

**Problem:** Gürültülü gri seviye görüntülerin bulanık kümeleme ile bölütlenmesi (segmentasyonu). Her piksel $c$ sınıftan birine atanacak.

**Mevcut yöntemlerin sınırlılıkları (makaleye göre):**

| Yöntem ailesi | Sorun |
|---|---|
| FCM | Uzamsal bilgi kullanmaz. Gürültü ve aykırı değerlere çok duyarlıdır. |
| PCM | Toplam üyelik kısıtı yoktur, gürültüye dayanıklıdır. Ama başlangıca duyarlıdır ve "çakışan kümeler" (coincident clusters) üretebilir. |
| PFCM | FCM üyeliği ile PCM tipikliğini birleştirir. Yine de uzamsal bilgi yoktur. |
| IT2FCM / IT2PFCM / IT2EPFCM | İki bulanıklaştırıcı ($m_1, m_2$) ile **üyelik belirsizliğini** (yüksek mertebeli belirsizlik) modeller. Uzamsal bilgi kullanmadığı için yüksek gürültüde başarısızdır. |
| FLICM | Yerel komşuluk bilgisini kullanır. Ama ağırlık $1/(1+sd)$ yalnızca **uzamsal mesafeye** bakar, gri seviye farkını yok sayar. Yüksek gürültüde komşuları aynı kümeye zorlamak hatalı olabilir. |
| Hepsi | Öklid uzaklığı kullanır. Öklid uzaklığı gürültüye duyarlıdır. |

**Neden bulanık mantık?** Piksel–sınıf ilişkisi doğası gereği belirsizdir: kenar pikselleri, kısmi hacim etkisi, gürültü. Bulanık üyelik bu belirsizliği "yumuşak" atama ile modeller. **Type-2** bulanık kümeler ise "üyelik derecesinin kendisi belirsiz" durumunu (yani bulanıklaştırıcı $m$ seçimindeki belirsizliği) bir **aralık** $[\underline{u}, \overline{u}]$ ile temsil eder. **Olabilirlikçi (possibilistic) tipiklik** ise gürültü piksellerinin tüm kümelere düşük tipiklik almasını sağlar ve böylece merkezleri daha az bozar.

**Uygulama alanları (makaledeki deneyler):** sentetik görüntüler, doğal görüntüler (BSDS500, MSRC), uzaktan algılama (AID), tıbbi görüntü (diz MR).

---

## 2. Makalenin Katkıları

1. **Olabilirlikçi-bulanık ağırlıklı yerel bilgi faktörü** $G^{\#}_{kj}$. FLICM'in bulanık faktörü üç açıdan genişletilir:
   - iki **ağırlıklı toplam fonksiyonu** $w_X$ ve $w_\zeta$ ile gri seviye farkları hesaba katılır,
   - tipiklik terimi $(1-\tau)^\theta$ eklenir,
   - Öklid uzaklığı yerine MuGIF tabanlı **non-Euclidean uzaklık** $D^{\#}$ kullanılır.
2. **MuGIF (mutually guided image filtering)** ile filtrelenmiş görüntü $\zeta$ hem uzaklığa hem yerel faktöre girer. Orijinal görüntü ile $\zeta$ arasındaki denge, piksel bazında **uyarlanır** ($\alpha_j, \beta_j$).
3. Amaç fonksiyonunun ikinci terimine yerel üyelik ortalamasına dayanan bir **olabilirlik ağırlık faktörü** $\omega_{kj}$ eklenir.
4. Tüm bunlar dört bulanıklaştırıcılı ($m_1, m_2, \theta_1, \theta_2$) **interval type-2** çerçevesine taşınır. Merkezler EKM tip indirgeme ile hesaplanır.

---

## 3. Yöntemin Bileşenleri (Teknik Özet)

### 3.1 MuGIF — Eq. (1)–(3)
Görsel $I$'nın referans $R$'ye göre **göreli yapısı**:

$$\mathcal{R}(I,R)=\sum_j\sum_{d\in\{h,v\}}\frac{|\nabla_d I_j|}{|\nabla_d R_j|}$$

Makale MuGIF'in **"dynamic only"** modunu kullanıyor. Bu modda görüntü kendi kendisinin rehberidir:

$$\zeta=\arg\min_I\; 2\delta_t\sum_i\sum_{d}\log\big(|\nabla_d I_i|\big)+\sigma_t\|I-I_0\|_2^2 \tag{3}$$

**Yorum:** $\log|\nabla I|$ küçük gradyanları (gürültü) güçlü cezalandırır, büyük gradyanları (kenarlar) görece az cezalandırır. Sonuç kenar koruyan bir düzleştirmedir. Çözüm için IRLS (iteratively reweighted least squares) kullanılır. Her iterasyonda seyrek bir doğrusal sistem çözülür:

$$\Big(\sigma_t\mathbf{I}+\delta_t\sum_d \mathbf{D}_d^\top \mathbf{W}_d \mathbf{D}_d\Big)\,\zeta^{(t+1)}=\sigma_t I_0,\qquad \mathbf{W}_d=\mathrm{diag}\Big(\tfrac{1}{\max(|\nabla_d\zeta^{(t)}|,\epsilon)^2}\Big)$$

Bu, Guo vd.'nin [MuGIF, TPAMI 2020] çözüm şemasıdır. Ayrıntısı uygulama aşamasında kaynakla doğrulanacak.

### 3.2 Ağırlıklı toplam fonksiyonları — Eq. (20)–(21)
$$w_X=\sum_{i\ne j}\exp\!\big[-a(x_i-x_j)^2\big],\qquad w_\zeta=\sum_{i\ne j}\exp\!\big[-a(\zeta_i-\zeta_j)^2\big],\qquad a=0.09$$
Merkez piksel ile komşuları arasındaki gri seviye benzerliğini ölçer (bkz. Belirsizlik B1).

### 3.3 Uyarlanır ağırlıklar — Eq. (23)–(25)
$$\Delta x' = h\,\exp(|x_j-\zeta_j|),\quad h>1;\qquad \alpha_j = 1/\Delta x',\qquad \beta_j=\Delta x'$$
Bir piksel ne kadar gürültülüyse $|x_j-\zeta_j|$ o kadar büyük olur. Bu durumda orijinal görüntünün ağırlığı $\alpha_j$ azalır, filtrelenmiş görüntünün ağırlığı $\beta_j$ artar. Bu değerler iterasyondan bağımsızdır ve **önceden** hesaplanır.

### 3.4 Non-Euclidean uzaklık
$$D^{\#}_{kj}=\alpha_j\big(1-K(x_j,v_k)\big)+\beta_j\big(1-K(\zeta_j,v_k)\big),\qquad K(x,v)=\exp\!\big(-\|x-v\|^2/\sigma_1^2\big)$$
Gauss çekirdeği **sınırlıdır** ($1-K\in[0,1)$). Bu yüzden aykırı bir pikselin uzaklığı doyuma ulaşır ve merkezi orantısız biçimde çekemez (Wu & Yang 2002, "Alternative C-means").

### 3.5 Yerel bilgi faktörü — Eq. (22), IT2 için (45)–(46)
$$G^{\#}_{kj}=\sum_{r\in N_j,\,r\ne j}\frac{w_X w_\zeta}{1+sd_{rj}}\,(1-u_{kr})^m(1-\tau_{kr})^\theta D^{\#}_{kr}$$
(Makalede indisler $kj$ olarak yazılmış. FLICM ile tutarlı olan $kr$ yorumu için bkz. B2.)

### 3.6 Type-1 model (EPFCM-WLI) — Eq. (26)
$$J=\sum_{k}\sum_{j}\big(C_Fu_{kj}^m+C_P\tau_{kj}^\theta\big)\big(D^{\#}_{kj}+G^{\#}_{kj}\big)+\sum_k\gamma_k\sum_j\omega_{kj}\,\tau_{kj}^{1/\theta}\big[\ln\tau_{kj}^{1/\theta}-1\big]$$
$$\omega_{kj}=\frac{1}{s_w}\sum_{r\in N_j}u_{kr}^m \quad\text{(B4)},\qquad \gamma_k=K\frac{\sum_j u_{kj}^m D_{kj}}{\sum_j u_{kj}^m},\;K=1 \tag{13}$$

**Güncelleme formülleri:**
- Üyelik: $u_{kj}=\Big[\sum_i\big(\tfrac{D^{\#}_{kj}+G^{\#}_{kj}}{D^{\#}_{ij}+G^{\#}_{ij}}\big)^{1/(m-1)}\Big]^{-1}$ (32)
- Tipiklik: $\tau_{kj}=\big(\exp(-W(\psi))\big)^{\theta/(\theta^2-1)}$, $\psi=\dfrac{\theta^2(\theta^2-1)C_P(D^{\#}_{kj}+G^{\#}_{kj})}{\gamma_k\omega_{kj}}$ (34). Burada $W$ Lambert-W fonksiyonudur.
- Merkez (sabit nokta): $v_k=\dfrac{\sum_j a_{kj}\big(\frac{\alpha_j}{\sigma_1^2}K_{x}x_j+\frac{\beta_j}{\sigma_2^2}K_{\zeta}\zeta_j\big)}{\sum_j a_{kj}\big(\frac{\alpha_j}{\sigma_1^2}K_{x}+\frac{\beta_j}{\sigma_2^2}K_{\zeta}\big)}$, $a_{kj}=C_Fu^m_{kj}+C_P\tau^\theta_{kj}$ (36)

> ✅ **Doğrulandı (bu proje):** (34)'ün (33) durağanlık koşulunu sağladığını ve tek değişkenli amaç fonksiyonunun sayısal minimumu ile aynı noktayı verdiğini 2000 rastgele parametre setinde kontrol ettik. Maksimum fark $3\times10^{-8}$ çıktı. (36)'nın sabit nokta iterasyonu da doğrudan minimizasyonla aynı merkezi verdi. $\theta>1$ şartı Lambert-W çözümünün tanımlı olması için gereklidir.

### 3.7 Interval Type-2 model (IT2-EPFCM-WLI) — Eq. (40)–(54)
Dört bulanıklaştırıcı $m_1,m_2,\theta_1,\theta_2$ kullanılır.
1. $G^{\#,1}$ (alt sınır $\underline u,\underline\tau$ ve $m_1,\theta_1$ ile) ve $G^{\#,2}$ (üst sınır $\overline u,\overline\tau$ ve $m_2,\theta_2$ ile) hesaplanır. (45–46)
2. $m_1$ ve $m_2$ ile iki üyelik hesaplanır. Küçüğü $\underline u$, büyüğü $\overline u$ olur. (43–44)
3. $\omega^{\#,1}=\text{yerel ort.}(\underline u^{m_1})$ ve $\omega^{\#,2}=\text{yerel ort.}(\overline u^{m_2})$. (41–42)
4. $\theta_1$ ve $\theta_2$ ile iki tipiklik hesaplanır. min ve max alınır. (47–48)
5. Birleşik aralık: $\varphi^{(1..4)}=C_F\{\underline u,\overline u\}+C_P\{\underline\tau,\overline\tau\}$. $\underline\varphi=\min$, $\overline\varphi=\max$. (49–50)
6. **EKM** (Wu & Mendel 2008) ile merkez aralığı $[\underline v_k,\overline v_k]$ hesaplanır. (51)
7. Tip indirgeme sonrası $v_k=(\underline v_k+\overline v_k)/2$ ve $\varphi_{kj}=(\underline\varphi+\overline\varphi)/2$. (53–54)
8. Durma koşulu: $\|v^{(t+1)}-v^{(t)}\|<\varepsilon$ veya $t\ge t_{max}$.
9. Sonuçta her piksel $\varphi_{kj}$'si en büyük kümeye atanır.

**Başlangıç:** $V^{(0)},U^{(0)}$ FCM ile elde edilir. Görüntü $[0,1]$'e normalize edilir. $\gamma_k$, $\zeta$, $w_X$, $w_\zeta$, $\alpha_j$, $\beta_j$ bir kez hesaplanır.

### 3.8 Sistem mimarisi (girdi → çıktı)

```
Gürültülü görüntü X ─┬─► normalize [0,1]
                     ├─► MuGIF (dynamic-only) ─► ζ
                     │        └─► |X−ζ| ─► α_j, β_j  (sabit)
                     ├─► w_X, w_ζ  (sabit)
                     └─► FCM başlangıcı ─► V⁰, U⁰, γ_k, T⁰
                                   │
          ┌────────────── iterasyon döngüsü ──────────────┐
          │ D# (kernel, X ve ζ)  →  G#,1 / G#,2            │
          │ → [u_, ū]  → ω#,1/ω#,2 → [τ_, τ̄] (Lambert-W)  │
          │ → [φ_, φ̄] → EKM → [v_, v̄] → v = orta nokta     │
          └──────────────── ‖Δv‖<ε ? ──────────────────────┘
                                   │
                    φ = (φ_+φ̄)/2  → argmax_k → segmentasyon haritası
```

**Bulanık mantık kavramlarıyla eşleştirme (sunum/rapor için):**
| Ders kavramı | Bu çalışmadaki karşılığı |
|---|---|
| Fuzzy set / membership | Piksel–küme üyeliği $u_{kj}\in[0,1]$ |
| Possibility theory | Tipiklik $\tau_{kj}$ (toplam kısıtı yok) |
| Type-2 / interval type-2 FS | Üyelik aralığı $[\underline u,\overline u]$, footprint of uncertainty (FOU) $m_1$ ile $m_2$ arasından üretilir |
| Type reduction | EKM ile merkez aralığı ve orta nokta |
| Defuzzification | $\varphi$ orta noktası ve maksimum üyelik ilkesi (argmax) |
| Fuzzy C-Means | Temel optimizasyon çerçevesi |

> Not: Bu çalışma kural tabanlı bir Mamdani/Sugeno sistemi **değildir**. Yönergedeki "membership function / rule base / inference / defuzzification" maddeleri bulanık kümeleme bağlamında yukarıdaki tabloya göre karşılanacaktır. Bunu raporda açıkça belirteceğiz.

---

## 4. Deneysel Düzen (Makaledeki)

| Öğe | Makaledeki değer |
|---|---|
| Karşılaştırılan yöntemler | PFCM, FLICM, DSFCM_N, FSC_LNML, IT2FCM, IT2PFCM, IT2EPFCM, IT2PFCM_SCFWCW |
| Metrikler | SA, NMI, Precision, Jaccard (GT varsa); PSNR, EI (GT yoksa) |
| Sentetik | 3 görüntü, 256×256, **%10 karışık gürültü** (Tablo 3), ablation için %5 (Tablo 1) |
| Gerçek | 7 doğal görüntü (BSDS500/MSRC; %10–20 gürültü), 3 uzaktan algılama (AID, %10), 3 diz MR (%10) |
| Parametreler | $a=0.09$, $K=1$, $C_F=0.6$, $C_P=0.4$, $m_1=\theta_1=2$, $m_2=\theta_2=3$ |
| Hesaplama | Ours en yavaş yöntem: sentetik görüntüde ~40 s, gerçek görüntüde 155–193 s. İterasyon sayısı 13–28. |

**Hedef aldığımız temel sonuç (Tablo 3, sentetik, %10 karışık gürültü):**

| Görüntü | Metrik | FLICM | IT2FCM | IT2PFCM | IT2EPFCM | **Ours** |
|---|---|---|---|---|---|---|
| row1 (2 sınıf) | SA | 0.9969 | 0.8653 | 0.8542 | 0.8537 | **0.9982** |
| row2 (çok sınıflı) | SA | 0.9216 | 0.7285 | 0.7408 | 0.7402 | **0.9849** |
| row3 (3 sınıf) | SA | 0.9768 | 0.7919 | 0.8044 | 0.8048 | **0.9956** |

---

## 5. Belirsizlikler, Eksik Bilgiler ve Bizim Kararlarımız

Yeniden üretilebilirlik açısından makalenin **en zayıf yanı** budur. Bu bölüm raporun *Reproduction Methodology* ve *Limitations* kısımlarına doğrudan girecek.

### 5.1 Belirtilmemiş parametreler
| Parametre | Makale | Bizim seçimimiz (gerekçe) |
|---|---|---|
| Komşuluk penceresi $s_w$ | yok | 3×3 (FLICM/KWFLICM standardı). 5×5 duyarlılık analizinde. |
| $\sigma_1,\sigma_2$ (çekirdek bant genişliği) | yok | Pilot deneyle seçilecek. Aday: veri varyansına dayalı bir kural (KWFLICM'deki gibi) veya ızgara arama. |
| $h$ ($>1$) | yok | Pilot deneyle seçilecek (aday aralık 1.1–3). |
| MuGIF $\delta_t, \sigma_t$, iterasyon, $\epsilon$ | yok | MuGIF makalesindeki varsayılanlardan başlanıp pilot deneyle ayarlanacak. |
| $\varepsilon$, $t_{max}$ | yok | $10^{-5}$, 100 |
| **"Karışık gürültü %p"** tanımı | "equal density" dışında tanım yok | Gauss + tuz-biber + speckle bileşenleri eşit yoğunlukta. Kesin tanım literatürden (Wei vd. 2022/2023) kontrol edilecek. Bulunamazsa açık bir tanım yapıp belgeleyeceğiz. |
| Sentetik görüntüler | yayımlanmamış | Fig. 1/3'teki şekillere benzer sentetik görüntüler üreteceğiz (2, 3, 4+ sınıf). |
| $T^{(0)}$ başlangıcı | yok | $U^{(0)}$ ile ve $G=0$ alınarak Eq. (34)'ten. |

### 5.2 Denklem düzeyindeki belirsizlikler
- **B1 — $w_X$ (Eq. 20):** Toplam $i=1..n$ (tüm görüntü) üzerinden yazılmış. Bu hem $O(n^2)$ maliyetli hem de $G$ içindeki komşu toplamıyla anlamsal olarak çelişiyor. Ayrıca $a=0.09$ ve $[0,1]$ normalizasyonu ile $\exp(-0.09\,d^2)\ge0.91$ olur, yani ağırlık neredeyse sabittir. Ölçek muhtemelen 0–255'tir. **Karar:** Dört yorum uygulandı: çift bazlı/toplam × [0,1]/[0,255]. Seçim, ayarlama görüntüleri üzerinde pilot deneyle yapıldı (`results/tables/pilot_params.csv`). **Kazanan:** Eq. (20)'nin komşulukla sınırlı literal hali `sum01`, yani $w_X(j)=\sum_{i\in N_j, i\ne j}\exp[-a(x_i-x_j)^2]$ ([0,1] ölçeği). Ortalama SA 0.978 oldu. Çift bazlı yorumlarda 0.80–0.90, 4 sınıflı F2'de ise 0.62'ye kadar düştü. Yorum: [0,1] ölçeğinde $w\approx s_w-1=8$ olur ve $w_Xw_\zeta\approx64$ katsayısı G#'yi uzaklığa göre baskın kılar. Yani bu terim pratikte **uzamsal düzenlileştirmenin şiddetini** belirliyor.
- **B2 — $G^{\#}_{kj}$ (Eq. 22/45/46):** Toplam $r$ üzerinden yapılırken terimler $u_{kj},\tau_{kj},D^{\#}_{kj}$ olarak yazılmış. Bu haliyle toplam yalnızca bir katsayıya dönüşür ve komşu bilgisi kaybolur. **Karar:** FLICM ile tutarlı olan $u_{kr},\tau_{kr},D^{\#}_{kr}$ yorumu.
- **B3 — EKM (Eq. 51):** Merkez formülü $x_j$ ile yazılmış ve Öklid formuna ait. Ama type-1 modelde merkez, çekirdek ve $\zeta$ içeren (36) ile güncelleniyor. **Karar:** (36)'daki etkin örnek $z_{kj}=\dfrac{\frac{\alpha_j}{\sigma_1^2}K_x x_j+\frac{\beta_j}{\sigma_2^2}K_\zeta\zeta_j}{\frac{\alpha_j}{\sigma_1^2}K_x+\frac{\beta_j}{\sigma_2^2}K_\zeta}$ ve ölçek $s_{kj}$ üzerinden **genelleştirilmiş EKM**: noktalar $z_{kj}$, ağırlık aralığı $[\underline\varphi s,\overline\varphi s]$. $s=1, z=x$ alındığında bu Eq. (51)'e indirgenir.
- **B4 — $\omega_{kj}$ (Eq. 27/41/42):** "$\sum_{k\in N_l}$" ve üst sınır $c$ yazımı tutarsız. **Karar:** $\omega_{kj}=\frac1{s_w}\sum_{r\in N_j}u_{kr}^m$ (k. kümenin yerel ortalama üyeliği).
- **B5 — $\gamma_k$ (Eq. 13):** Hangi $m$ ve $D$ ile hesaplandığı belirsiz. **Karar:** FCM başlangıcından, $m=m_1$ ile, bir kez (Algoritma 1 bunu başlangıçta hesaplıyor). Uzaklık olarak **modelin kullandığı uzaklık** ($D^{\#}$ ya da Öklid) alınır. Böylece $\psi$ içindeki $(D^{\#}+G^{\#})/\gamma_k$ oranı ölçekten bağımsız olur.
- **B6 — PSNR (Eq. 59):** "Orijinal ile segmente görüntü" arasında tanımlı, ama segmente görüntünün nasıl kurulduğu belirtilmemiş. Makaledeki değerler (ör. S1'de 59 dB) denediğimiz hiçbir makul tanımla elde edilemiyor. **Karar:** Her segment, gürültüsüz görüntünün o segmentteki ortalamasıyla doldurulur ve sonuç gürültüsüz görüntüyle karşılaştırılır (kusursuz bölütlemede 100 dB sınırı). Mutlak PSNR değerleri makaleyle karşılaştırılmaz; yalnızca yöntem sıralamaları karşılaştırılır. EI ise doğal logaritma ile gürültüsüz görüntü üzerinden hesaplanır. Makaledeki S1 değerleri (≈0.70 ≈ ln 2) bu tanımla tutarlıdır.
- **B7 — Merkez türevi:** (35)'te $G^{\#}$'nin $v_k$'ya bağımlılığı yok sayılmış. Bu FLICM'deki standart yaklaşımdır. Biz de aynısını yapacağız ve rapora not düşeceğiz.

---

## 6. Eleştirel Değerlendirme (ilk izlenim)

**Güçlü yönler**
- Sınırlı (bounded) çekirdek uzaklığı, uyarlanır $\alpha/\beta$ ve tipiklik birlikte gürültüye karşı üç ayrı savunma katmanı oluşturuyor.
- Kapalı form güncellemeler var ve tipiklik için Lambert-W türetmesi doğru (doğruladık).
- Kapsamlı karşılaştırma: 8 yöntem, 4 görüntü türü.

**Zayıf yönler / riskler**
- **Yeniden üretilebilirlik:** Birçok kritik parametre ($\sigma_{1,2}$, $h$, $s_w$, MuGIF parametreleri, gürültü tanımı) verilmemiş, kod yok.
- **Denklem yazım hataları/tutarsızlıklar:** B1–B4.
- **Hesaplama maliyeti:** En yavaş yöntem. Sentetik görüntüde PFCM'den yaklaşık 20 kat yavaş. Makale de bunu sınırlılık olarak kabul ediyor.
- **Ablation eksik:** MuGIF'in, $w_X/w_\zeta$'nın ve Type-2'nin katkısı ayrı ayrı ölçülmemiş. Yalnızca $\omega$ (Tablo 1) ve "MuGIF+G birlikte" (Tablo 2, GT olmadan) var.
- **Adil karşılaştırma şüphesi:** Yöntemler aynı ön-filtreyi kullanmıyor. Kazancın ne kadarının kümeleme modelinden, ne kadarının yalnızca MuGIF ön-filtresinden geldiği belirsiz.
- **Metrik seçimi:** Gerçek görüntülerde yalnızca PSNR/EI var (GT yok). EI birkaç durumda FLICM lehine çıkıyor.
- **Tek tekrar:** İstatistiksel anlamlılık (tekrar sayısı, std) raporlanmamış. Gürültü rastgele olduğu halde sonuçlar tek koşu.
- Makale gri seviye geçişlerinde zayıflığı kendisi kabul ediyor (diz MR örneği).

Bu eksikler **özgün katkımızın doğal gerekçesini** oluşturuyor (bkz. §8).

---

## 7. Minimum Reproduction Requirement (MRR) Önerimiz

Hoca ayrı bir MRR vermediği için kendi MRR'mizi tanımlıyoruz:

1. **MuGIF (dynamic-only)** filtresinin uygulanması.
2. **IT2-EPFCM-WLI**'nin tam uygulanması (type-1 EPFCM-WLI ara modeli dahil).
3. Karşılaştırma yöntemleri: **FCM, PFCM, FLICM, IT2FCM, IT2PFCM, IT2EPFCM**. DSFCM_N, FSC_LNML ve IT2PFCM_SCFWCW her biri ayrı ve karmaşık birer yöntem olduğu için kapsam dışı. Gerekçe raporda verilecek. Zaman kalırsa biri eklenebilir.
4. **Yeniden üretilecek deneyler:**
   - **E1 (ana deney):** Tablo 3. Sentetik 3 görüntü, %10 karışık gürültü. SA, NMI, Precision, Jaccard, PSNR, EI.
   - **E2:** Tablo 1. $\omega$ ablation, type-1 ve type-2 karşılaştırması, %5 gürültü.
   - **E3 (opsiyonel):** Tablo 6–7 tarzı $m_2/\theta_2$ duyarlılığı ve Fig. 7 $C_P$ duyarlılığı.
   - **E4:** BSDS500'den birkaç gerçek görüntü (PSNR/EI ve varsa GT ile).
5. Sonuçların makaledeki sayılarla karşılaştırılması ve farkların nedenlerinin tartışılması.

---

## 8. Özgün Katkı Adayları (Checkpoint 4'te kesinleşecek)

| # | Katkı | Gerekçe (§6'dan) | Yönergedeki türü |
|---|---|---|---|
| **A** | **Bileşen bazlı ablation:** MuGIF / $w_X w_\zeta$ / tipiklik / $\omega$ / Type-2 sırayla çıkarılır | Makalede eksik. Hangi bileşen ne kadar katkı sağlıyor? | Ablation study, T1–T2 karşılaştırması |
| **B** | **Adil ön-filtre karşılaştırması ve filtre değişimi:** MuGIF yerine guided / bilateral / NLM / median. Ayrıca baseline'lara da aynı ön-filtre verilerek karşılaştırma | Kazancın kaynağı belirsiz. MuGIF pahalı. | Yöntem değişikliği, hesaplama maliyeti |
| **C** | **Gürültü robustluğu eğrisi:** %0–30 aralığında, birden çok gürültü türü, çoklu tohum ile ortalama ± std | Makalede tek koşu ve tek seviye var | Robustness analizi |
| **D** | **Hızlandırma:** vektörize/konvolüsyon tabanlı $G$ hesaplaması | En büyük pratik sınırlılık | Performans optimizasyonu |

**Önerimiz:** Ana katkı **B**, destekleyici katkılar **A + C**. D zaten iyi bir uygulamanın doğal sonucu olacak ve süre karşılaştırmasıyla raporlanacak.

---

## 9. Sonraki Adımlar
- [ ] Checkpoint 2: deney planı, karışık gürültü tanımının literatürden doğrulanması, sentetik görüntülerin üretilmesi
- [ ] Literatür taraması (doğrulanmış kaynaklarla)
- [ ] Checkpoint 3: baseline algoritmaların ve IT2-EPFCM-WLI'nin kodlanması
