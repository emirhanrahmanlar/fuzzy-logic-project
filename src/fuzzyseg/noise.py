"""Gürültü modelleri.

Referans makale "p% karışık gürültü (eşit yoğunlukta)" ifadesini tanımlamıyor.
Bu projede MATLAB `imnoise` davranışını taklit eden aşağıdaki tanım kullanılır
(bkz. docs/01_makale_analizi.md, §5.1 ve docs/02_deney_plani.md):

    mixed(p) = salt&pepper(d=p) ∘ speckle(v=p) ∘ gaussian(0, v=p)

Her adımdan sonra [0, 1] aralığına kırpılır. Bu tanımın makaleyle uyumu,
uzamsal bilgi kullanmayan IT2FCM'in iki sınıflı görüntüde makaledeki
SA≈0.865 değerine yakın sonuç vermesiyle kalibre edilmiştir.
"""
from __future__ import annotations

import numpy as np


def gaussian(img, var, rng):
    """Toplamsal sıfır ortalamalı Gauss gürültüsü (imnoise 'gaussian', 0, var)."""
    return np.clip(img + rng.normal(0.0, np.sqrt(var), img.shape), 0, 1)


def salt_pepper(img, density, rng):
    """Tuz-biber gürültüsü: piksellerin `density` oranı yarı yarıya 0/1 olur."""
    out = img.copy()
    r = rng.random(img.shape)
    out[r < density / 2] = 0.0
    out[(r >= density / 2) & (r < density)] = 1.0
    return out


def speckle(img, var, rng):
    """Çarpımsal gürültü J = I + n·I, n ~ U(-a, a), Var(n)=var (imnoise 'speckle')."""
    a = np.sqrt(3.0 * var)
    n = rng.uniform(-a, a, img.shape)
    return np.clip(img + n * img, 0, 1)


def mixed(img, p, rng):
    """p yoğunluklu karışık gürültü (Gauss → speckle → tuz-biber)."""
    out = gaussian(img, p, rng)
    out = speckle(out, p, rng)
    return salt_pepper(out, p, rng)


NOISES = {"gaussian": gaussian, "salt_pepper": salt_pepper, "speckle": speckle, "mixed": mixed}


def add_noise(img, kind="mixed", level=0.1, seed=0):
    """Tek giriş noktası: img ∈ [0,1], kind ∈ NOISES, level=yoğunluk/varyans."""
    rng = np.random.default_rng(seed)
    img = np.asarray(img, dtype=np.float64)
    if level <= 0:
        return img.copy()
    return NOISES[kind](img, level, rng)
