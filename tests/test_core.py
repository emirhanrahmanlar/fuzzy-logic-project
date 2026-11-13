"""Birim testleri: türetmelerin ve yardımcı fonksiyonların doğruluğu.

Çalıştırma:  pytest -q
"""
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.optimize import minimize_scalar

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fuzzyseg import metrics, noise, synthetic  # noqa: E402
from fuzzyseg.proposed import _Model  # noqa: E402
from fuzzyseg.typereduction import km_interval  # noqa: E402
from fuzzyseg.utils import shift  # noqa: E402


def _km_iterative(z, a, b, right, iters=200):
    """Klasik Karnik–Mendel iterasyonu (karşılaştırma için referans uygulama)."""
    o = np.argsort(z); z, a, b = z[o], a[o], b[o]
    w = 0.5 * (a + b); y = (w @ z) / w.sum()
    for _ in range(iters):
        s = np.searchsorted(z, y, side="right")
        w = np.r_[a[:s], b[s:]] if right else np.r_[b[:s], a[s:]]
        y_new = (w @ z) / w.sum()
        if abs(y_new - y) < 1e-14:
            break
        y = y_new
    return y


def test_km_matches_iterative():
    rng = np.random.default_rng(0)
    for _ in range(50):
        n = rng.integers(5, 300)
        z = rng.random(n); a = rng.random(n) * 0.5; b = a + rng.random(n) * 0.5
        vl, vr = km_interval(z, a, b)
        assert vl == pytest.approx(_km_iterative(z, a, b, right=False), abs=1e-10)
        assert vr == pytest.approx(_km_iterative(z, a, b, right=True), abs=1e-10)
        assert vl <= vr


def test_lambert_typicality_is_minimizer():
    """Eq. (34): τ, C τ^θ A + γω τ^{1/θ}(ln τ^{1/θ} − 1) fonksiyonunun minimumudur."""
    x = np.zeros((1, 1))
    m = _Model(x, 1, "none", None, False, False, False, "none", 3, 0.09, 1.5, None, None, 0.6, 0.4)
    rng = np.random.default_rng(1)
    for _ in range(200):
        th = rng.uniform(1.2, 5); A = rng.uniform(1e-3, 3); g = rng.uniform(1e-2, 2); w = rng.uniform(0.05, 1)
        tau = m.typicality(np.full((1, 1, 1), A), np.full((1, 1, 1), w), np.array([g]), th)[0, 0, 0]
        f = lambda t: 0.4 * t ** th * A + g * w * t ** (1 / th) * (np.log(t ** (1 / th)) - 1)
        ref = minimize_scalar(f, bounds=(1e-12, 1), method="bounded", options={"xatol": 1e-12}).x
        assert tau == pytest.approx(ref, abs=1e-6)


def test_shift_direction():
    a = np.arange(9.0).reshape(3, 3)
    assert shift(a, 0, 1)[1, 1] == a[1, 2]
    assert shift(a, 1, 0)[1, 1] == a[2, 1]


def test_metrics_perfect_and_permuted():
    _, gt, _ = synthetic.get("S2")
    perm = (gt + 1) % 4                   # etiketler permütasyonlu ama bölütleme kusursuz
    assert metrics.sa(perm, gt) == 1.0
    assert metrics.nmi(perm, gt) == pytest.approx(1.0)
    p, j = metrics.precision_jaccard(perm, gt)
    assert p == 1.0 and j == 1.0


def test_noise_reproducible_and_bounded():
    img, _, _ = synthetic.get("S1")
    a = noise.add_noise(img, "mixed", 0.1, seed=3)
    b = noise.add_noise(img, "mixed", 0.1, seed=3)
    assert np.array_equal(a, b) and a.min() >= 0 and a.max() <= 1
