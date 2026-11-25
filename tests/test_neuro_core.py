"""tools/neuro_core.py の試験 (実機なし・ファイルを data/ に書かない)。

  python tests/test_neuro_core.py

1. 手がかりあり: W を押している間だけ TP9 の α が下がる偽の特徴 → 正解率が偶然の比較用より十分上、「使える」になる
2. 手がかりなし: 押し方 (長く押す・よく押す) と、ゆっくりしたずれだけ → 「使える」にならない
3. 保存して読み直せる
"""
from __future__ import annotations

import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import neuro_core as nc  # noqa: E402


def press_pattern(n, rng, mean_on=16, mean_off=24):
    y = np.zeros(n, dtype=int); i = 0; on = False
    while i < n:
        d = int(rng.exponential(mean_on if on else mean_off)) + 2
        y[i:i + d] = on; i += d; on = not on
    return y


def simulate(effect: float, minutes: float = 20.0, seed: int = 1):
    rng = np.random.default_rng(seed)
    acts = ["W", "LMB"]
    names = nc.feature_names(nc.CH)
    L = nc.OnlineLearner(acts, len(names), seed=seed)
    n = int(minutes * 60 / nc.HOP_S)
    yW = press_pattern(n, rng); yL = press_pattern(n, rng, 6, 40)
    drift = np.cumsum(rng.normal(0, 0.01, (n, len(names))), axis=0)      # ゆっくりしたずれ
    sm = np.zeros(len(names))
    for k in range(n):
        sm = 0.6 * sm + 0.4 * rng.normal(0, 0.3, len(names))            # 窓が重なるので隣とは似ている
        x = -1.0 + drift[k] + sm
        if yW[k]:
            x[names.index("TP9_α")] -= effect * 0.3
        L.observe(k * nc.HOP_S, x, np.array([yW[k], yL[k]]))
        L.train_step(); L.train_step()
    return L


def main() -> int:
    t0 = time.time()
    L = simulate(effect=1.5)
    s = L.score(0)
    print("手がかりあり W: 正解率 %.2f 偶然 %.2f (押 %d / 離 %d) 使える=%s" % (s["acc"], s["null"], s["pos"], s["neg"], L.ready(0)))
    assert s["acc"] > 0.65 and s["acc"] - s["null"] > 0.1 and L.ready(0), s
    s1 = L.score(1)
    print("  手がかりなし LMB: 正解率 %.2f 偶然 %.2f 使える=%s" % (s1["acc"], s1["null"], L.ready(1)))
    assert not L.ready(1), s1
    L0 = simulate(effect=0.0, seed=2)
    s0 = L0.score(0)
    print("手がかりなし W: 正解率 %.2f 偶然 %.2f 使える=%s" % (s0["acc"], s0["null"], L0.ready(0)))
    assert not L0.ready(0), s0
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "m.npz"
        names = nc.feature_names(nc.CH)
        L.save(p, {"feature_names": names})
        L2 = nc.OnlineLearner(["W", "LMB"], len(names))
        L2.load(p, now=0.0, expect_feats=names)
        x = np.full(len(names), -1.0)
        assert np.allclose(L2.proba(x), L.proba(x)), "読み直した重みが違う"
        assert L2.m_n > 0
    # 接触不良の電極 (mask=False) は、値が暴れていても重みが 0 のまま、ほかの電極から学べる
    names = nc.feature_names(nc.CH); rng = np.random.default_rng(3)
    Lm = nc.OnlineLearner(["W"], len(names))
    bad = np.array(["AF7" in n for n in names])
    for k in range(3000):
        y = (k // 20) % 2
        x = rng.normal(0, 0.3, len(names)) - 1
        x[names.index("TP9_α")] -= 0.4 * y
        x[bad] = rng.normal(0, 50, bad.sum())
        Lm.observe(k * 0.25, x, np.array([y]), mask=~bad); Lm.train_step()
    print("接触不良の電極の重み %.3f (0 のはず)、正直 %.2f" % (np.abs(Lm.W[0][bad]).max(), Lm.score(0)["acc"]))
    assert np.abs(Lm.W[0][bad]).max() == 0 and Lm.score(0)["acc"] > 0.65
    kp = nc.KeyPlanner(["W", "S", "A"])
    for _ in range(10):
        held = kp.update(np.array([0.9, 0.95, 0.8]), [True, True, True])
    assert held == {"S", "A"}, held
    print("OK (%.0f 秒)" % (time.time() - t0))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
