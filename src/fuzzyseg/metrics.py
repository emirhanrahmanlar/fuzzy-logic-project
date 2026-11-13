"""Değerlendirme metrikleri (referans makale §4.1, Eq. 55–63).

Kümeleme etiketleri keyfi olduğundan GT gerektiren tüm metriklerden önce
Macar algoritmasıyla etiket eşleme yapılır (utils.match_labels).
Çok sınıflı durumda Precision ve Jaccard sınıf bazında hesaplanıp
ortalaması alınır (macro-average).
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import normalized_mutual_info_score

from .utils import match_labels


def sa(pred, gt):
    """Segmentation accuracy (Eq. 55): doğru sınıflanan piksel oranı."""
    p = match_labels(pred, gt)
    return float(np.mean(p == gt))


def nmi(pred, gt):
    """Normalized mutual information (Eq. 56): 2·MI / (H(I)+H(GT))."""
    return float(normalized_mutual_info_score(gt.ravel(), pred.ravel(), average_method="arithmetic"))


def precision_jaccard(pred, gt):
    """Macro Precision (Eq. 57) ve macro Jaccard (Eq. 58)."""
    p = match_labels(pred, gt)
    precs, jacs = [], []
    for k in np.unique(gt):
        tp = np.count_nonzero((p == k) & (gt == k))
        fp = np.count_nonzero((p == k) & (gt != k))
        fn = np.count_nonzero((p != k) & (gt == k))
        precs.append(tp / (tp + fp) if tp + fp else 0.0)
        jacs.append(tp / (tp + fp + fn) if tp + fp + fn else 0.0)
    return float(np.mean(precs)), float(np.mean(jacs))


def psnr(reference, reconstructed):
    """PSNR (Eq. 59), görüntüler [0,1] ölçeğinde verilir, 255'e ölçeklenerek hesaplanır.

    Makalede "orijinal görüntü ile segmente görüntü" arasında tanımlıdır.
    Segmente görüntü, her pikselin küme merkezi gri değeriyle değiştirilmesiyle
    kurulur (bkz. analiz dokümanı B6).
    """
    a = np.asarray(reference, dtype=np.float64) * 255.0
    b = np.asarray(reconstructed, dtype=np.float64) * 255.0
    mse = np.mean((a - b) ** 2)
    if mse <= 1e-12:
        return 100.0
    return float(10.0 * np.log10(255.0 ** 2 / mse))


def ei(image, pred):
    """Entropi tabanlı bilgi ölçütü EI = E1 + E2 (Eq. 60–63, Zhang vd./Gong vd.).

    E1: bölgeler içi gri seviye entropilerinin piksel sayısıyla ağırlıklı ortalaması,
    E2: bölge boyutlarının (layout) entropisi. Doğal logaritma, 256 gri seviye.
    `image` olarak (varsa) gürültüsüz referans görüntü verilir. Düşük EI daha iyidir.
    """
    q = np.clip(np.round(np.asarray(image) * 255), 0, 255).astype(np.int64).ravel()
    lab = np.asarray(pred).ravel()
    n = lab.size
    e1 = e2 = 0.0
    for k in np.unique(lab):
        reg = q[lab == k]
        nk = reg.size
        cnt = np.bincount(reg, minlength=256)
        pz = cnt[cnt > 0] / nk
        e1 += (nk / n) * float(-(pz * np.log(pz)).sum())
        e2 += -(nk / n) * np.log(nk / n)
    return float(e1 + e2)


def evaluate(pred, gt=None, clean=None, centers=None):
    """Tüm metrikleri sözlük olarak döndürür.

    pred: etiket haritası (H, W); gt: GT etiketleri; clean: gürültüsüz görüntü [0,1];
    centers: küme merkezleri (PSNR için yeniden kurma).
    """
    out = {}
    if gt is not None:
        out["SA"] = sa(pred, gt)
        out["NMI"] = nmi(pred, gt)
        out["Precision"], out["Jaccard"] = precision_jaccard(pred, gt)
    if clean is not None:
        out["PSNR"] = psnr(clean, piecewise_reconstruction(clean, pred))
        out["EI"] = ei(clean, pred)
    return out


def piecewise_reconstruction(image, pred):
    """Her segmenti, gürültüsüz görüntünün o segmentteki ortalamasıyla doldurur.

    Makalenin PSNR tanımı (Eq. 59) "segmente görüntü"yü tanımlamadığından
    (bkz. B6) tekrarlanabilir bir tanım seçilmiştir: kusursuz bölütlemede
    yeniden kurma gürültüsüz görüntüye eşit olur (PSNR → 100 dB sınırı).
    Mutlak değerler makaleyle doğrudan karşılaştırılamaz; yöntemler arası
    sıralama karşılaştırılır.
    """
    img = np.asarray(image, dtype=np.float64)
    out = np.empty_like(img)
    for k in np.unique(pred):
        msk = pred == k
        out[msk] = img[msk].mean()
    return out
