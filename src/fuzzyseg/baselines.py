"""Karşılaştırma (baseline) algoritmaları.

    FCM      — Bezdek vd. (1984)
    PFCM     — Pal vd. (2005)
    FLICM    — Krinidis & Chatzis (2010)
    IT2FCM   — Hwang & Rhee (2007)
    IT2PFCM  — Ji vd. (2014)          (referans makale Eq. 12–19)
    IT2EPFCM — Sotudian & Zarandi (2021), referans makalenin formalizmiyle:
               Lambert-W tipiklik, Öklid uzaklığı, yerel bilgi yok (bkz. proposed.py)

Tüm algoritmalar aynı arayüzü kullanır:
    alg(img, c, **params) -> SegResult
img: (H, W) gri görüntü [0,1]. Kod tamamen vektörizedir; kümeler ilk eksendedir
(U.shape = (c, H, W)).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from .typereduction import km_centers
from .utils import EPS, neighbor_offsets, shift


@dataclass
class SegResult:
    labels: np.ndarray          # (H, W) küme etiketleri
    U: np.ndarray               # (c, H, W) nihai (karar) üyelikleri
    V: np.ndarray               # (c,) küme merkezleri
    n_iter: int
    time: float
    extra: dict = field(default_factory=dict)


def _finish(U, V, n_iter, t0, **extra):
    """Kümeleri merkeze göre sıralar (tekrarlanabilir etiketler) ve sonucu paketler."""
    order = np.argsort(V)
    U, V = U[order], V[order]
    return SegResult(np.argmax(U, axis=0), U, V, n_iter, time.perf_counter() - t0, extra)


def init_centers(x, c):
    """Deterministik başlangıç: gri seviye kantilleri (tekrarlanabilirlik için)."""
    return np.quantile(x, (np.arange(c) + 0.5) / c)


def fcm_membership(D, m):
    """FCM üyeliği (Eq. 5): u_kj = 1 / Σ_i (D_kj / D_ij)^{1/(m-1)}."""
    D = np.maximum(D, EPS)
    p = D ** (-1.0 / (m - 1.0))
    return p / p.sum(axis=0, keepdims=True)


def sqdist(x, V):
    """(c, H, W) kare Öklid uzaklıkları."""
    return (x[None] - V[:, None, None]) ** 2


def gamma_k(U, D, m, K=1.0):
    """PCM ceza katsayısı (Eq. 13): γ_k = K Σ u^m D / Σ u^m."""
    um = U ** m
    return K * (um * D).sum(axis=(1, 2)) / np.maximum(um.sum(axis=(1, 2)), EPS)


# ------------------------------------------------------------------ FCM
def fcm(img, c, m=2.0, eps=1e-5, max_iter=300, V0=None):
    t0 = time.perf_counter()
    x = np.asarray(img, dtype=np.float64)
    V = init_centers(x, c) if V0 is None else np.array(V0, float)
    for it in range(1, max_iter + 1):
        U = fcm_membership(sqdist(x, V), m)
        um = U ** m
        V_new = (um * x).sum(axis=(1, 2)) / um.sum(axis=(1, 2))
        done = np.max(np.abs(V_new - V)) < eps
        V = V_new
        if done:
            break
    U = fcm_membership(sqdist(x, V), m)
    return _finish(U, V, it, t0)


# ------------------------------------------------------------------ PFCM
def pfcm(img, c, m=2.0, eta=2.0, a=0.6, b=0.4, K=1.0, eps=1e-5, max_iter=300):
    """PFCM: J = Σ (a u^m + b t^η) D + Σ γ_k Σ (1 − t)^η."""
    t0 = time.perf_counter()
    x = np.asarray(img, dtype=np.float64)
    init = fcm(x, c, m=m)
    V = init.V.copy()
    gam = gamma_k(init.U, sqdist(x, V), m, K)
    for it in range(1, max_iter + 1):
        D = sqdist(x, V)
        U = fcm_membership(D, m)
        T = 1.0 / (1.0 + (b * D / gam[:, None, None]) ** (1.0 / (eta - 1.0)))
        w = a * U ** m + b * T ** eta
        V_new = (w * x).sum(axis=(1, 2)) / w.sum(axis=(1, 2))
        done = np.max(np.abs(V_new - V)) < eps
        V = V_new
        if done:
            break
    D = sqdist(x, V)
    U = fcm_membership(D, m)
    T = 1.0 / (1.0 + (b * D / gam[:, None, None]) ** (1.0 / (eta - 1.0)))
    return _finish(a * U + b * T, V, it, t0)


# ------------------------------------------------------------------ FLICM
def flicm_G(x, U, V, m, window=3):
    """FLICM bulanık faktörü (Eq. 8): G_kj = Σ_{r≠j} (1−u_kr)^m ||x_r − v_k||² / (1 + d_rj)."""
    G = np.zeros_like(U)
    term = (1.0 - U) ** m * sqdist(x, V)
    for dy, dx, d in neighbor_offsets(window):
        G += shift(term, dy, dx) / (1.0 + d)
    return G


def flicm(img, c, m=2.0, window=3, eps=1e-5, max_iter=300):
    t0 = time.perf_counter()
    x = np.asarray(img, dtype=np.float64)
    init = fcm(x, c, m=m)
    U, V = init.U, init.V.copy()
    for it in range(1, max_iter + 1):
        D = sqdist(x, V)
        G = flicm_G(x, U, V, m, window)
        U = fcm_membership(D + G, m)
        um = U ** m
        V_new = (um * x).sum(axis=(1, 2)) / um.sum(axis=(1, 2))
        done = np.max(np.abs(V_new - V)) < eps
        V = V_new
        if done:
            break
    return _finish(U, V, it, t0)


# ------------------------------------------------------------------ IT2FCM
def it2_membership(D1, D2, m1, m2):
    """Aralık üyelik (Eq. 10–11 / 14–15): iki bulanıklaştırıcıyla üyelik, min/max."""
    ua, ub = fcm_membership(D1, m1), fcm_membership(D2, m2)
    return np.minimum(ua, ub), np.maximum(ua, ub)


def it2fcm(img, c, m1=2.0, m2=3.0, eps=1e-5, max_iter=300):
    t0 = time.perf_counter()
    x = np.asarray(img, dtype=np.float64)
    V = fcm(x, c, m=m1).V.copy()
    xf = x.reshape(-1)
    for it in range(1, max_iter + 1):
        D = sqdist(x, V)
        lo, up = it2_membership(D, D, m1, m2)
        vl, vr = km_centers(xf, lo.reshape(c, -1), up.reshape(c, -1))
        V_new = 0.5 * (vl + vr)
        done = np.max(np.abs(V_new - V)) < eps
        V = V_new
        if done:
            break
    D = sqdist(x, V)
    lo, up = it2_membership(D, D, m1, m2)
    return _finish(0.5 * (lo + up), V, it, t0)


# ------------------------------------------------------------------ IT2PFCM
def interval_combine(ulo, uup, tlo, tup, CF, CP):
    """Eq. (18–19)/(49–50): dört kombinasyonun min/max'ı ile birleşik aralık φ."""
    combos = [CF * ulo + CP * tlo, CF * ulo + CP * tup, CF * uup + CP * tlo, CF * uup + CP * tup]
    st = np.stack(combos)
    return st.min(axis=0), st.max(axis=0)


def it2pfcm(img, c, m1=2.0, m2=3.0, th1=2.0, th2=3.0, CF=0.6, CP=0.4, K=1.0,
            eps=1e-5, max_iter=300):
    t0 = time.perf_counter()
    x = np.asarray(img, dtype=np.float64)
    init = fcm(x, c, m=m1)
    V = init.V.copy()
    gam = gamma_k(init.U, sqdist(x, V), m1, K)[:, None, None]
    xf = x.reshape(-1)

    def step(V):
        D = sqdist(x, V)
        ulo, uup = it2_membership(D, D, m1, m2)
        ta = 1.0 / (1.0 + (CP * D / gam) ** (1.0 / (th1 - 1.0)))   # Eq. 16–17
        tb = 1.0 / (1.0 + (CP * D / gam) ** (1.0 / (th2 - 1.0)))
        return interval_combine(ulo, uup, np.minimum(ta, tb), np.maximum(ta, tb), CF, CP)

    for it in range(1, max_iter + 1):
        plo, pup = step(V)
        vl, vr = km_centers(xf, plo.reshape(c, -1), pup.reshape(c, -1))
        V_new = 0.5 * (vl + vr)
        done = np.max(np.abs(V_new - V)) < eps
        V = V_new
        if done:
            break
    plo, pup = step(V)
    return _finish(0.5 * (plo + pup), V, it, t0)


def it2epfcm(img, c, **kw):
    """IT2EPFCM: önerilen çerçevenin tüm yerel/filtre bileşenleri kapalı hali."""
    from .proposed import it2_epfcm_wli
    return it2_epfcm_wli(img, c, filter_name="none", use_kernel=False, use_G=False,
                         use_omega=False, **kw)


ALGORITHMS = {"FCM": fcm, "PFCM": pfcm, "FLICM": flicm, "IT2FCM": it2fcm,
              "IT2PFCM": it2pfcm, "IT2EPFCM": it2epfcm}
