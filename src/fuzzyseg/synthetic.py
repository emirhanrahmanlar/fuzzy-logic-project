"""Sentetik test görüntüleri (256×256, piksel değerleri [0,1], GT etiketli).

Referans makalenin sentetik görüntüleri yayımlanmadığı için Fig. 1 ve Fig. 3'teki
şekillerin yapısını (sınıf sayısı, gri seviyeler, düz/eğri sınırlar, ince
yapılar) taklit eden görüntüler üretilir. Görüntüler birebir aynı değildir;
bu fark raporda sınırlılık olarak belirtilir.

    S1 : 2 sınıf  (Fig. 3 row1 benzeri: disk + çubuklar, siyah/beyaz)
    S2 : 3 sınıf  (Fig. 3 row2 benzeri: çapraz bant, halka, ince yapılar)
    S3 : 3 sınıf  (Fig. 3 row3 benzeri: eğri sınırlar, yakın gri seviyeler)
    F1 : 2 sınıf  (Fig. 1 row1 benzeri: dikey bölünme)
    F2 : 4 sınıf  (Fig. 1 row2 benzeri: yarım disk, kemer, tam disk)
"""
from __future__ import annotations

import numpy as np

N = 256


def _grid(n=N):
    y, x = np.mgrid[0:n, 0:n].astype(np.float64)
    return y, x


def s1(n=N):
    y, x = _grid(n)
    gt = np.zeros((n, n), dtype=np.int64)
    gt[(x - 0.36 * n) ** 2 + (y - 0.5 * n) ** 2 <= (0.2 * n) ** 2] = 1      # disk
    gt[(np.abs(y - 0.5 * n) <= 0.05 * n) & (x <= 0.2 * n)] = 1             # sol yatay çubuk
    gt[(x >= 0.66 * n) & (x <= 0.80 * n) & (y >= 0.2 * n) & (y <= 0.8 * n)] = 1  # dikey çubuk
    gt[(x >= 0.87 * n) & (y >= 0.08 * n) & (y <= 0.92 * n)] = 1            # sağ kenar bloğu
    levels = np.array([0.0, 1.0])
    return levels[gt], gt


def s2(n=N):
    """3 sınıf: siyah (0), gri (0.45), beyaz (1) — makaledeki gri seviyelerden ölçüldü."""
    y, x = _grid(n)
    gt = np.zeros((n, n), dtype=np.int64)
    gt[x > 0.5 * n] = 1                                                   # sağ yarı gri
    d = (x + y - n) / np.sqrt(2)
    gt[np.abs(d + 0.05 * n) <= 0.06 * n] = 2                              # çapraz beyaz bant
    r = np.sqrt((x - 0.62 * n) ** 2 + (y - 0.42 * n) ** 2)
    gt[(r >= 0.17 * n) & (r <= 0.24 * n)] = 2                             # halka (Ø)
    gt[(np.abs(x - 0.18 * n) <= 0.04 * n) & (y >= 0.25 * n) & (y <= 0.6 * n)] = 2  # "i" gövdesi
    gt[(x - 0.18 * n) ** 2 + (y - 0.15 * n) ** 2 <= (0.05 * n) ** 2] = 2  # "i" noktası
    gt[(x - 0.2 * n) ** 2 + (y - 0.82 * n) ** 2 <= (0.07 * n) ** 2] = 2   # alt sol disk
    gt[(x - 0.85 * n) ** 2 + (y - 0.85 * n) ** 2 <= (0.06 * n) ** 2] = 2  # alt sağ disk
    levels = np.array([0.0, 0.45, 1.0])
    return levels[gt], gt


def s3(n=N):
    y, x = _grid(n)
    gt = np.full((n, n), 1, dtype=np.int64)                               # zemin: koyu gri
    gt[y < 0.45 * n + 0.12 * n * np.sin(2 * np.pi * x / n)] = 0           # üst: siyah, dalgalı sınır
    blob = ((x - 0.62 * n) / (0.26 * n)) ** 2 + ((y - 0.62 * n) / (0.34 * n)) ** 2 <= 1
    blob &= y > 0.25 * n
    gt[blob] = 2                                                          # açık gri eğri bölge
    levels = np.array([0.0, 0.35, 0.65])
    return levels[gt], gt


def f1(n=N):
    y, x = _grid(n)
    gt = (x >= 0.5 * n).astype(np.int64)
    levels = np.array([0.0, 0.65])
    return levels[gt], gt


def f2(n=N):
    y, x = _grid(n)
    gt = np.full((n, n), 2, dtype=np.int64)                               # zemin açık gri
    gt[x > 0.5 * n] = 0                                                   # sağ siyah
    arch = (((x - 0.75 * n) / (0.25 * n)) ** 2 + ((y - 0.45 * n) / (0.45 * n)) ** 2 <= 1) & (y > 0)
    gt[arch & (x > 0.5 * n)] = 0
    gt[(x <= 0.5 * n) & (y > 0.62 * n)] = 1                               # sol alt koyu gri
    half = ((x - 0.25 * n) ** 2 + (y - 0.35 * n) ** 2 <= (0.2 * n) ** 2) & (x <= 0.25 * n)
    gt[half] = 1                                                          # sol yarım disk
    gt[(x <= 0.5 * n) & (x > 0.25 * n) & (y < 0.62 * n) & (y > 0.15 * n) &
       ((x - 0.25 * n) ** 2 + (y - 0.35 * n) ** 2 <= (0.2 * n) ** 2)] = 0  # yarım diskin siyah yarısı
    gt[(x - 0.32 * n) ** 2 + (y - 0.8 * n) ** 2 <= (0.17 * n) ** 2] = 3   # alt beyaz disk
    levels = np.array([0.0, 0.33, 0.65, 1.0])
    return levels[gt], gt


IMAGES = {"S1": s1, "S2": s2, "S3": s3, "F1": f1, "F2": f2}


def get(name: str, n: int = N):
    """(görüntü, gt, c) döndürür."""
    img, gt = IMAGES[name](n)
    return img, gt, int(gt.max() + 1)
