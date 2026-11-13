"""Sunum için problem görseli: S2 orijinal, %10 gürültülü, FCM ve Ours sonucu."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fuzzyseg.experiment import FIGS, make_noisy, save_grid  # noqa: E402
from fuzzyseg.baselines import fcm  # noqa: E402
from fuzzyseg.proposed import it2_epfcm_wli  # noqa: E402

img, gt, c, x = make_noisy("S2", "mixed", 0.10, 0)
a, b = fcm(x, c), it2_epfcm_wli(x, c)
save_grid([[img, x], [a.labels / (c - 1), b.labels / (c - 1)]], ["Orijinal / FCM", "%10 karışık gürültü / Ours"],
          FIGS / "fig_problem.png", cell=1.9)
