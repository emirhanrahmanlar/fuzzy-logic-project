"""Interval type-2 küme merkezleri için tip indirgeme (Karnik–Mendel ailesi).

Bir aralık ağırlıklı ortalamanın uç noktaları

    v_L = min_{w_j ∈ [a_j, b_j]}  Σ w_j z_j / Σ w_j ,   v_R = max (...)

KM teorisine göre noktalar sıralandığında tek bir "geçiş noktası" s ile elde edilir
(referans makale Eq. 51):  v_L için j ≤ s noktalarında üst ağırlık b, j > s'de alt
ağırlık a; v_R için tersi. KM ve EKM (Wu & Mendel 2008) bu s'yi iteratif olarak arar.
Burada aynı optimum, tüm geçiş noktaları kümülatif toplamlarla O(n log n)
sürede **tam olarak** taranarak bulunur; sonuç KM/EKM ile özdeştir, ancak
yakınsama/başlangıç sorunu yoktur ve tamamen vektörize çalışır.
"""
from __future__ import annotations

import numpy as np


def km_interval(z, a, b):
    """Tek küme için [v_L, v_R].

    z: noktalar (n,), a: alt ağırlıklar (n,), b: üst ağırlıklar (n,), 0 ≤ a ≤ b.
    """
    order = np.argsort(z, kind="stable")
    z, a, b = z[order], a[order], b[order]
    az, bz = a * z, b * z
    # s = 0..n : ilk s nokta bir ağırlık, kalanı diğer ağırlık
    cb, cbz = np.r_[0.0, np.cumsum(b)], np.r_[0.0, np.cumsum(bz)]
    ca, caz = np.r_[0.0, np.cumsum(a)], np.r_[0.0, np.cumsum(az)]
    ta, taz, tb, tbz = ca[-1], caz[-1], cb[-1], cbz[-1]
    # v_L: küçük z'lere üst ağırlık
    num_l = cbz + (taz - caz)
    den_l = cb + (ta - ca)
    # v_R: küçük z'lere alt ağırlık
    num_r = caz + (tbz - cbz)
    den_r = ca + (tb - cb)
    with np.errstate(invalid="ignore", divide="ignore"):
        vl = np.nanmin(np.where(den_l > 0, num_l / den_l, np.nan))
        vr = np.nanmax(np.where(den_r > 0, num_r / den_r, np.nan))
    return float(vl), float(vr)


def km_centers(Z, A, B):
    """Tüm kümeler için merkez aralıkları.

    Z: (c, n) veya (n,) noktalar (kümeye özgü olabilir), A, B: (c, n) ağırlık sınırları.
    Dönüş: vL (c,), vR (c,)
    """
    c = A.shape[0]
    Z = np.broadcast_to(Z, A.shape)
    vl, vr = np.empty(c), np.empty(c)
    for k in range(c):
        vl[k], vr[k] = km_interval(Z[k], A[k], B[k])
    return vl, vr
