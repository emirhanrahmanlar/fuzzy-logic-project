"""Ortak yardımcı fonksiyonlar: normalizasyon, komşuluk işlemleri, etiket eşleme."""
from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment

EPS = 1e-12


def normalize01(img: np.ndarray) -> np.ndarray:
    """Görüntüyü [0, 1] aralığına doğrusal olarak ölçekler (float64)."""
    img = np.asarray(img, dtype=np.float64)
    lo, hi = img.min(), img.max()
    if hi - lo < EPS:
        return np.zeros_like(img)
    return (img - lo) / (hi - lo)


def neighbor_offsets(window: int = 3, include_center: bool = False):
    """(dy, dx, uzamsal_mesafe) üçlülerini döndürür. window tek sayı olmalı."""
    r = window // 2
    offs = []
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            if dy == 0 and dx == 0 and not include_center:
                continue
            offs.append((dy, dx, float(np.hypot(dy, dx))))
    return offs


def shift(arr: np.ndarray, dy: int, dx: int) -> np.ndarray:
    """Son iki eksende (H, W) kaydırma; kenarlarda yansıtmalı (reflect) doldurma.

    Dönen dizinin (i, j) elemanı arr[..., i+dy, j+dx] değeridir; yani komşu
    pikselin değerini merkez pikselin konumuna getirir.
    """
    if dy == 0 and dx == 0:
        return arr
    pad = [(0, 0)] * (arr.ndim - 2) + [(abs(dy), abs(dy)), (abs(dx), abs(dx))]
    p = np.pad(arr, pad, mode="reflect")
    H, W = arr.shape[-2:]
    y0, x0 = abs(dy) + dy, abs(dx) + dx
    return p[..., y0:y0 + H, x0:x0 + W]


def local_mean(arr: np.ndarray, window: int = 3) -> np.ndarray:
    """Merkez dahil pencere ortalaması (son iki eksende)."""
    acc = np.zeros_like(arr, dtype=np.float64)
    offs = neighbor_offsets(window, include_center=True)
    for dy, dx, _ in offs:
        acc += shift(arr, dy, dx)
    return acc / len(offs)


def match_labels(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    """Tahmin etiketlerini GT etiketlerine Macar algoritmasıyla eşler.

    Kümeleme etiketleri keyfi olduğundan (küme 0 ≠ sınıf 0), metrik
    hesabından önce örtüşmeyi maksimize eden birebir eşleme bulunur.
    """
    p_lab, g_lab = np.unique(pred), np.unique(gt)
    C = np.zeros((p_lab.size, g_lab.size))
    for a, pl in enumerate(p_lab):
        pm = pred == pl
        for b, gl in enumerate(g_lab):
            C[a, b] = np.count_nonzero(pm & (gt == gl))
    rows, cols = linear_sum_assignment(-C)
    mapping = {p_lab[r]: g_lab[c] for r, c in zip(rows, cols)}
    out = np.full_like(gt, fill_value=-1)
    for pl, gl in mapping.items():
        out[pred == pl] = gl
    return out


def labels_from_centers(labels: np.ndarray, centers: np.ndarray) -> np.ndarray:
    """Etiket haritasını küme merkezi gri değerleriyle yeniden kurar (PSNR için)."""
    return np.asarray(centers, dtype=np.float64).ravel()[labels]


def sort_by_center(U: np.ndarray, V: np.ndarray):
    """Kümeleri merkez değerine göre sıralar (tekrarlanabilir etiketleme için)."""
    order = np.argsort(np.asarray(V).ravel())
    return U[order], np.asarray(V).ravel()[order]
