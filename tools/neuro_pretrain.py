"""neuro_play.py の録音 (data/play_<日時>_<名前>_*) を時間の順に流し直して、学習器を作り直す。

本番 (neuro_play.py) と同じ特徴・同じ正解 (直前 1 秒の半分以上押していたか)・同じ学習器で、
接触が緑 (良) でない電極は除いて学ぶ。ゲーム外の窓は学ばない。

  python tools/neuro_pretrain.py data/play_20261125_1500_yuki data/play_20261125_1511_yuki --person yuki --out data/neuro/yuki_pretrain.npz

できたファイルを data/neuro/<名前>.npz に置けば、次の neuro_play.py の起動で引き継がれる
(neuro_play.py が動いている間は、1 分ごとに上書きされるので置かない)。
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
import lag_scan as ls  # noqa: E402
import neuro_core as nc  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("prefixes", nargs="+")
    ap.add_argument("--person", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--actions", default="W,S,A,D,Space,LMB")
    ap.add_argument("--ears-only", action="store_true")
    ap.add_argument("--steps", type=int, default=10, help="窓 1 つごとに重みを直す回数 (本番は 毎秒 40 回 ÷ 4 窓)")
    a = ap.parse_args()
    actions = a.actions.split(",")
    chans = ["TP9", "TP10"] if a.ears_only else list(nc.CH)
    names = nc.feature_names(chans)
    L = nc.OnlineLearner(actions, len(names))
    t0 = time.time()
    n_bad = {c: 0 for c in chans}; n_win = 0; n_train = 0
    for pre in sorted(a.prefixes):
        d = ls.build(pre, actions)
        Y, V = ls.labels(d, 0.0)
        t, x, _, _ = ls.load(pre)
        fm = nc.FeatureMaker(256.0, chans)
        ie = np.searchsorted(t, d["t"])
        for j, i in enumerate(ie):
            raw = x[max(0, i - 1024):i]
            if len(raw) < 1024:
                continue
            f = fm(raw)
            m = fm.feature_mask()
            for c, b in zip(chans, fm.bad):
                n_bad[c] += int(b)
            n_win += 1
            if not np.all(np.isfinite(f)):
                continue
            L.observe(float(d["t"][j]), f, Y[j], clean=bool(d["clean"][j]), train=bool(V[j]), mask=m)
            if V[j] and m.any():
                n_train += 1
                for _ in range(a.steps):
                    L.train_step()
        print("%s: 窓 %d" % (Path(pre).name, len(ie)), flush=True)
    print("学習した窓 %d / %d、緑でなく除いた電極: %s" % (
        n_train, n_win, {c: "%.0f%%" % (100 * v / max(1, n_win)) for c, v in n_bad.items()}))
    for i, k in enumerate(actions):
        s = L.score(i)
        f = lambda v: "--" if not np.isfinite(v) else "%.0f%%" % (100 * v)  # noqa: E731
        print("  %-6s 今 %4s  正直 %4s  偶然 %4s  (押 %d)" % (k, f(s["now"]), f(s["acc"]), f(s["null"]), s["pos_now"]))
    out = Path(a.out)
    L.save(out, {"feature_names": names, "person": a.person, "chans": chans,
                 "saved": time.strftime("%Y-%m-%d %H:%M"), "n_trained_total": n_train,
                 "pretrained_from": [Path(p).name for p in a.prefixes],
                 "scores": {k: L.score(i) for i, k in enumerate(actions)}})
    print("→ %s (%.0f 秒)" % (out, time.time() - t0))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
