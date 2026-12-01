"""Referans makalenin önerdiği yöntem.

    epfcm_wli     — Type-1 EPFCM-WLI (Eq. 20–36)
    it2_epfcm_wli — IT2-EPFCM-WLI ("Ours", Eq. 40–54, Algoritma 1)

Her bileşen bir anahtarla açılıp kapatılabilir. Bu sayede aynı kod hem
IT2EPFCM baseline'ını (hepsi kapalı) hem de ablation deneylerini üretir:

    filter_name : ζ'yi üreten filtre ('mugif' | 'guided' | 'bilateral' | 'nlm' | 'median' | 'none')
    use_kernel  : True → non-Euclidean D# (Eq. 22 altı), False → (x − v)²
    use_G       : yerel bilgi faktörü G# (Eq. 45–46)
    use_omega   : olabilirlik ağırlık faktörü ω (Eq. 41–42); False → ω = 1
    w_mode      : w_X, w_ζ yorumu (bkz. analiz B1):
                  'pair01' | 'pair255' | 'sum01' | 'sum255' | 'none'

Makaledeki belirsizliklere verilen kararlar docs/01_makale_analizi.md §5'te.
"""
from __future__ import annotations

import time

import numpy as np
from scipy.special import lambertw

from . import filters
from .baselines import _finish, fcm, fcm_membership, gamma_k, interval_combine
from .typereduction import km_centers
from .utils import EPS, local_mean, neighbor_offsets, shift


# ------------------------------------------------------------ ön hesaplamalar
def auto_bandwidth(img):
    """KWFLICM (Gong vd. 2013) tarzı veri güdümlü çekirdek genişliği:
    σ = std(||x_j − x̄||)."""
    d = np.abs(img - img.mean())
    if d.size < 2:          # tek pikselde std tanımsız (testlerde 1×1 görüntü)
        return 1.0
    return float(max(np.std(d, ddof=1), 1e-3))


def adaptive_weights(x, zeta, h):
    """Eq. (23)–(25): Δx' = h·exp(|x − ζ|), α = 1/Δx', β = Δx'."""
    dx = h * np.exp(np.abs(x - zeta))
    return 1.0 / dx, dx


def neighbor_weights(x, zeta, window, a, w_mode):
    """Her komşu ofseti için w_X·w_ζ / (1 + sd_rj) ağırlık haritaları (liste)."""
    offs = neighbor_offsets(window)
    if w_mode == "none":
        return [(dy, dx, np.full(x.shape, 1.0 / (1.0 + d))) for dy, dx, d in offs]
    scale = 255.0 if w_mode.endswith("255") else 1.0
    xs, zs = x * scale, zeta * scale
    pair = [(dy, dx, d, np.exp(-a * (shift(xs, dy, dx) - xs) ** 2),
             np.exp(-a * (shift(zs, dy, dx) - zs) ** 2)) for dy, dx, d in offs]
    if w_mode.startswith("pair"):
        return [(dy, dx, wx * wz / (1.0 + d)) for dy, dx, d, wx, wz in pair]
    # 'sum': Eq. (20)'nin komşulukla sınırlı literal hali — piksel başına skaler
    WX = sum(p[3] for p in pair)
    WZ = sum(p[4] for p in pair)
    return [(dy, dx, WX * WZ / (1.0 + d)) for dy, dx, d, _, _ in pair]


class _Model:
    """Uzaklık, yerel faktör, tipiklik ve merkez hesaplarını kapsülleyen yardımcı."""

    def __init__(self, x, c, filter_name, filter_kw, use_kernel, use_G, use_omega,
                 w_mode, window, a, h, sigma1, sigma2, CF, CP):
        self.x, self.c = x, c
        self.use_kernel, self.use_G, self.use_omega = use_kernel, use_G, use_omega
        self.window, self.CF, self.CP = window, CF, CP
        self.zeta = filters.apply(x, filter_name, **(filter_kw or {}))
        self.alpha, self.beta = adaptive_weights(x, self.zeta, h)
        self.s1 = sigma1 if sigma1 else auto_bandwidth(x)
        self.s2 = sigma2 if sigma2 else auto_bandwidth(self.zeta)
        self.nw = neighbor_weights(x, self.zeta, window, a, w_mode) if use_G else None

    # D#_kj = α(1 − K(x, v)) + β(1 − K(ζ, v))   veya   (x − v)²
    def distance(self, V):
        Vb = V[:, None, None]
        if not self.use_kernel:
            return (self.x[None] - Vb) ** 2
        Kx = np.exp(-((self.x[None] - Vb) ** 2) / self.s1 ** 2)
        Kz = np.exp(-((self.zeta[None] - Vb) ** 2) / self.s2 ** 2)
        return self.alpha * (1.0 - Kx) + self.beta * (1.0 - Kz)

    # G#_kj = Σ_{r≠j} [w_X w_ζ / (1+sd_rj)] (1 − u_kr)^m (1 − τ_kr)^θ D#_kr   (B2: kr yorumu)
    def local_factor(self, U, T, D, m, th):
        if not self.use_G:
            return 0.0
        term = (1.0 - U) ** m * (1.0 - T) ** th * D
        G = np.zeros_like(D)
        for dy, dx, w in self.nw:
            G += w * shift(term, dy, dx)
        return G

    # ω_kj = (1/s_w) Σ_{r∈N_j} u_kr^m   (B4)
    def omega(self, U, m):
        if not self.use_omega:
            return np.ones_like(U)
        return np.maximum(local_mean(U ** m, self.window), EPS)

    # τ = (exp(−W(ψ)))^{θ/(θ²−1)},  ψ = θ²(θ²−1) C_P (D#+G#) / (γ ω)   (Eq. 34 / 47–48)
    def typicality(self, DG, om, gam, th):
        psi = th ** 2 * (th ** 2 - 1.0) * self.CP * DG / (gam[:, None, None] * om)
        psi = np.maximum(psi, 0.0)
        Wv = lambertw(psi).real
        e = np.where(psi > 1e-12, Wv / np.maximum(psi, 1e-300), 1.0)   # exp(−W(ψ)) = W(ψ)/ψ
        return np.clip(e, 0.0, 1.0) ** (th / (th ** 2 - 1.0))

    # Eq. (36): merkez = etkin örnek z'nin s ağırlıklı ortalaması
    def center_terms(self, V):
        """Kümeye özgü etkin örnekler z (c, H, W) ve ölçekler s (c, H, W)."""
        if not self.use_kernel:
            return np.broadcast_to(self.x, (self.c,) + self.x.shape), np.ones((self.c,) + self.x.shape)
        Vb = V[:, None, None]
        wx = self.alpha / self.s1 ** 2 * np.exp(-((self.x[None] - Vb) ** 2) / self.s1 ** 2)
        wz = self.beta / self.s2 ** 2 * np.exp(-((self.zeta[None] - Vb) ** 2) / self.s2 ** 2)
        s = wx + wz
        z = (wx * self.x + wz * self.zeta) / np.maximum(s, EPS)
        return z, s


def _common_init(img, c, m, K, model_kw):
    x = np.asarray(img, dtype=np.float64)
    init = fcm(x, c, m=m)
    model = _Model(x, c, **model_kw)
    V = init.V.copy()
    D0 = model.distance(V)
    gam = gamma_k(init.U, D0, m, K)       # B5: γ, kullanılan uzaklıkla tutarlı ölçekte
    return x, init, model, V, gam


DEFAULTS = dict(filter_name="mugif", filter_kw=None, use_kernel=True, use_G=True, use_omega=True,
                w_mode="sum01", window=3, a=0.09, h=1.5, sigma1=None, sigma2=None, CF=0.6, CP=0.4)


def _split(kw):
    model_kw = {k: kw.pop(k, v) for k, v in DEFAULTS.items()}
    if model_kw["filter_name"] == "mugif" and model_kw["filter_kw"] is None:
        model_kw["filter_kw"] = {"lam": 0.1, "eps": 0.1}
    return model_kw


# ------------------------------------------------------------ Type-1
def epfcm_wli(img, c, m=2.0, th=2.0, K=1.0, eps=1e-5, max_iter=100, **kw):
    """Type-1 EPFCM-WLI (Eq. 26–36)."""
    t0 = time.perf_counter()
    model_kw = _split(kw)
    x, init, model, V, gam = _common_init(img, c, m, K, model_kw)
    U = init.U
    T = model.typicality(model.distance(V), model.omega(U, m), gam, th)
    for it in range(1, max_iter + 1):
        D = model.distance(V)
        G = model.local_factor(U, T, D, m, th)
        U = fcm_membership(D + G, m)                                   # Eq. 32
        T = model.typicality(D + G, model.omega(U, m), gam, th)        # Eq. 34
        aw = model.CF * U ** m + model.CP * T ** th
        z, s = model.center_terms(V)
        V_new = (aw * s * z).sum(axis=(1, 2)) / np.maximum((aw * s).sum(axis=(1, 2)), EPS)  # Eq. 36
        done = np.max(np.abs(V_new - V)) < eps
        V = V_new
        if done:
            break
    return _finish(model.CF * U + model.CP * T, V, it, t0, zeta=model.zeta)


# ------------------------------------------------------------ Interval Type-2
def it2_epfcm_wli(img, c, m1=2.0, m2=3.0, th1=2.0, th2=3.0, K=1.0, eps=1e-5,
                  max_iter=100, **kw):
    """IT2-EPFCM-WLI — referans makalenin Algoritma 1'i."""
    t0 = time.perf_counter()
    model_kw = _split(kw)
    x, init, model, V, gam = _common_init(img, c, m1, K, model_kw)
    c_ = c
    # başlangıç: alt = üst = FCM üyeliği; tipiklik G = 0 ile Eq. (47–48)'den
    Ulo = Uup = init.U
    D = model.distance(V)
    ta = model.typicality(D, model.omega(Ulo, m1), gam, th1)
    tb = model.typicality(D, model.omega(Uup, m2), gam, th2)
    Tlo, Tup = np.minimum(ta, tb), np.maximum(ta, tb)
    history = []
    for it in range(1, max_iter + 1):
        D = model.distance(V)
        G1 = model.local_factor(Ulo, Tlo, D, m1, th1)                  # Step 1 (Eq. 45)
        G2 = model.local_factor(Uup, Tup, D, m2, th2)                  #        (Eq. 46)
        ua, ub = fcm_membership(D + G1, m1), fcm_membership(D + G2, m2)
        Ulo, Uup = np.minimum(ua, ub), np.maximum(ua, ub)              # Step 2 (Eq. 43–44)
        om1, om2 = model.omega(Ulo, m1), model.omega(Uup, m2)          # Step 3 (Eq. 41–42)
        ta = model.typicality(D + G1, om1, gam, th1)
        tb = model.typicality(D + G2, om2, gam, th2)
        Tlo, Tup = np.minimum(ta, tb), np.maximum(ta, tb)              # Step 4 (Eq. 47–48)
        plo, pup = interval_combine(Ulo, Uup, Tlo, Tup, model.CF, model.CP)  # Step 5 (Eq. 49–50)
        z, s = model.center_terms(V)                                   # Step 6 (genelleştirilmiş EKM, B3)
        vl, vr = km_centers(z.reshape(c_, -1), (plo * s).reshape(c_, -1), (pup * s).reshape(c_, -1))
        V_new = 0.5 * (vl + vr)                                        # Step 7 (Eq. 53)
        delta = float(np.max(np.abs(V_new - V)))
        history.append(delta)
        V = V_new
        if delta < eps:
            break
    phi = 0.5 * (plo + pup)                                            # Step 8 (Eq. 54)
    return _finish(phi, V, it, t0, zeta=model.zeta, history=history,
                   phi_lo=plo, phi_up=pup)
