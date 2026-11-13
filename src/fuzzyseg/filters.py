"""Görüntü filtreleri.

* mugif      : Mutually Guided Image Filtering, "dynamic only" modu
               (Guo vd., ACM MM 2017; TPAMI 2020) — referans makalenin Eq. (3)'ü.
* guided     : He vd. (2013) guided filter (kendi kendine rehberli)
* bilateral  : Tomasi & Manduchi (1998) bilateral filtre (OpenCV)
* nlm        : Buades vd. (2005) non-local means (scikit-image)
* median     : medyan filtre (scipy)

Son dördü özgün katkı B'de (ön-filtre değişimi / adil karşılaştırma) kullanılır.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.ndimage import median_filter, uniform_filter
from scipy.sparse.linalg import spsolve


# ---------------------------------------------------------------- MuGIF
def _diff_ops(H, W):
    """İleri fark operatörleri D_h, D_v (Neumann sınırı: son satır/sütunda 0)."""
    def d1(n):
        e = np.ones(n)
        D = sp.diags([-e, e[:-1]], [0, 1], shape=(n, n), format="lil")
        D[n - 1, n - 1] = 0.0
        return D.tocsr()
    Dh = sp.kron(sp.eye(H), d1(W), format="csr")   # yatay (x) türev
    Dv = sp.kron(d1(H), sp.eye(W), format="csr")   # dikey (y) türev
    return Dh, Dv


def mugif(img, lam=0.02, eps=0.01, n_iter=10):
    """Dynamic-only muGIF:  min_T  2δ Σ log|∇_d T| + σ ||T − T0||²   (Eq. 3)

    IRLS ile çözülür: log|g| teriminin |g_old| etrafındaki ikinci dereceden
    üst sınırı g²/(2 g_old²) olduğundan her iterasyonda

        (I + λ Σ_d D_dᵀ W_d D_d) T = T0,   W_d = diag(1 / max(|D_d T_old|, ε)²)

    seyrek sistemi çözülür (λ = δ/σ). Küçük gradyanlar (gürültü) büyük ağırlık
    alıp düzleştirilir; büyük gradyanlar (kenarlar) korunur.
    """
    T0 = np.asarray(img, dtype=np.float64)
    H, W = T0.shape
    Dh, Dv = _diff_ops(H, W)
    t0 = T0.ravel()
    t = t0.copy()
    I = sp.eye(H * W, format="csr")
    for _ in range(n_iter):
        wh = 1.0 / np.maximum(np.abs(Dh @ t), eps) ** 2
        wv = 1.0 / np.maximum(np.abs(Dv @ t), eps) ** 2
        A = I + lam * (Dh.T @ sp.diags(wh) @ Dh + Dv.T @ sp.diags(wv) @ Dv)
        t = spsolve(A.tocsc(), t0)
    return np.clip(t.reshape(H, W), 0.0, 1.0)


# ---------------------------------------------------------------- diğerleri
def guided(img, radius=4, eps=0.01):
    """Kendi kendine rehberli guided filter (He vd. 2013), O(n) kutu filtreleriyle."""
    I = np.asarray(img, dtype=np.float64)
    size = 2 * radius + 1
    mean_I = uniform_filter(I, size, mode="reflect")
    var_I = uniform_filter(I * I, size, mode="reflect") - mean_I ** 2
    a = var_I / (var_I + eps)
    b = mean_I - a * mean_I
    return uniform_filter(a, size, mode="reflect") * I + uniform_filter(b, size, mode="reflect")


def bilateral(img, d=7, sigma_color=0.15, sigma_space=3.0):
    import cv2
    return cv2.bilateralFilter(np.asarray(img, np.float32), d, sigma_color, sigma_space).astype(np.float64)


def nlm(img, h=0.12, patch_size=5, patch_distance=6):
    from skimage.restoration import denoise_nl_means
    return denoise_nl_means(np.asarray(img, np.float64), h=h, patch_size=patch_size,
                            patch_distance=patch_distance, fast_mode=True)


def median(img, size=3):
    return median_filter(np.asarray(img, np.float64), size=size, mode="reflect")


FILTERS = {"mugif": mugif, "guided": guided, "bilateral": bilateral, "nlm": nlm, "median": median}


def apply(img, name="mugif", **kw):
    if name in (None, "none"):
        return np.asarray(img, dtype=np.float64).copy()
    return FILTERS[name](img, **kw)
