"""direction_cues.py で録ったデータで、「どの方向を意識したか」がどれだけ当たるかを調べる。

  python tools/direction_analyze.py data/dir_20261111_1500        # 末尾の _eeg.csv などは付けない

当てる問題: 5 択 (4 方向 + 休み) / 4 方向 / 左か右か / 前か後ろか / 動くか休みか
手がかり  : 脳波 (θ α β の帯域パワー) / 脳波 (まばたき・筋電・頭の動きが混ざった試行を除く) /
            眼電 (額の遅い電位・まばたき) / 筋電 (20〜45 Hz) / 頭の動き (ジャイロ) / 全部
答え合わせ: ブロックごとに分け、学習に使っていないブロックで当てる (同じブロックの癖で当たったことにしない)
偶然かどうか: 正解をブロックの中で並べ替えて同じことを 200 回やり、それより当たった割合 (p 値) を出す

「脳波だけ (混ざりを除く)」が偶然より当たって、初めて「脳波で当たった」と言える。
眼電・筋電・頭の動きで当たっている場合、それは目や筋肉で当てている。
結果は logs/<データ名>/analysis.txt に書く。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import warnings

import numpy as np
from scipy import signal

ROOT = Path(__file__).resolve().parent.parent
warnings.filterwarnings("ignore", category=UserWarning)
WIN = (0.5, 3.0)          # 合図からこの区間を使う (秒)
PRE = (-0.5, 0.0)         # 眼電の基準 (合図の直前)
BANDS = {"θ": (4, 8), "α": (8, 13), "β": (13, 30)}
CH = ["TP9", "AF7", "AF8", "TP10"]
DIRS = ["前", "後ろ", "左", "右"]


def load(prefix: str):
    import csv
    p = Path(prefix)
    with open(str(p) + "_eeg.csv", encoding="utf-8") as f:
        rd = csv.reader(f); head = next(rd)
        rows = np.array([[float(v) for v in r] for r in rd if r])
    idx = [head.index(c) for c in CH]
    t = rows[:, 0]; x = rows[:, idx]
    gyro = []
    imu = Path(str(p) + "_imu.csv")
    if imu.exists():
        with open(imu, encoding="utf-8") as f:
            rd = csv.reader(f); next(rd)
            gyro = [(float(r[0]), float(r[2]), float(r[3]), float(r[4])) for r in rd if r and r[1] == "gyro"]
    gyro = np.array(gyro) if gyro else np.zeros((0, 4))
    ev = [json.loads(l) for l in open(str(p) + "_events.jsonl", encoding="utf-8")]
    return t, x, gyro, ev


def preprocess(t, x):
    d = np.diff(t)
    fs = 1.0 / float(np.median(d[d > 0])) if np.any(d > 0) else 256.0   # 録音をつないだ時の空き時間に引きずられないよう中央値で
    fs = 256.0 if abs(fs - 256) < 5 else fs
    n = signal.tf2sos(*signal.iirnotch(50.0, 30.0, fs=fs))
    xn = signal.sosfiltfilt(n, x - np.median(x, axis=0), axis=0)
    eeg = signal.sosfiltfilt(signal.butter(4, (1, 45), btype="bandpass", fs=fs, output="sos"), xn, axis=0)
    emg = signal.sosfiltfilt(signal.butter(4, (20, 45), btype="bandpass", fs=fs, output="sos"), xn, axis=0)
    eog = signal.sosfiltfilt(signal.butter(2, 6, btype="lowpass", fs=fs, output="sos"), xn[:, [1, 2]], axis=0)
    return fs, eeg, emg, eog


def epochs(t, fs, eeg, emg, eog, gyro, ev):
    cues = [e for e in ev if e["type"] == "cue"]
    keys = [e for e in ev if e["type"] == "key_down"]
    feats = {k: [] for k in ("eeg", "eog", "emg", "mov")}
    y, grp, flags, rts, key_ok = [], [], [], [], []
    for c in cues:
        t0 = c["wall"]
        i0, i1 = np.searchsorted(t, t0 + WIN[0]), np.searchsorted(t, t0 + WIN[1])
        j0, j1 = np.searchsorted(t, t0 + PRE[0]), np.searchsorted(t, t0 + PRE[1])
        if i1 - i0 < int(fs * (WIN[1] - WIN[0]) * 0.9) or j1 <= j0:
            continue            # データが欠けている試行は使わない
        seg = eeg[i0:i1]
        f, p = signal.welch(seg, fs=fs, nperseg=min(256, len(seg)), axis=0)
        bp = [np.log10(p[(f >= lo) & (f < hi)].mean(axis=0) + 1e-12) for lo, hi in BANDS.values()]
        feats["eeg"].append(np.concatenate(bp))
        e = eog[i0:i1] - eog[j0:j1].mean(axis=0)
        heog = e[:, 1] - e[:, 0]; veog = e.mean(axis=1)
        peak = float(np.abs(eog[i0:i1]).max())
        feats["eog"].append([heog.mean(), heog[-int(fs * 0.5):].mean(), veog.mean(), peak])
        em = np.log10((emg[i0:i1] ** 2).mean(axis=0) + 1e-12)
        feats["emg"].append(em)
        if len(gyro):
            g = gyro[(gyro[:, 0] >= t0 + WIN[0]) & (gyro[:, 0] < t0 + WIN[1]), 1:]
            g = g - np.median(gyro[:, 1:], axis=0)
            mv = np.r_[np.abs(g).mean(axis=0), g.mean(axis=0)] if len(g) else np.zeros(6)
        else:
            mv = np.zeros(6)
        feats["mov"].append(mv)
        flags.append({"blink": peak > 100, "mov": bool(np.abs(mv[:3]).max() > 15)})
        y.append(c["cls"]); grp.append(c.get("block", 0))
        k = [kk for kk in keys if c["wall"] <= kk["wall"] < c["wall"] + WIN[1] + 0.5]
        if c["key"]:
            rts.append(k[0]["wall"] - c["wall"] if k else np.nan)
            key_ok.append(bool(k) and k[0]["key"] == c["key"])
    F = {k: np.array(v) for k, v in feats.items()}
    emg_all = F["emg"].mean(axis=1)
    hi = emg_all > np.median(emg_all) + np.log10(3.0)          # 筋電が中央値の 3 倍超
    for fl, h in zip(flags, hi):
        fl["emg"] = bool(h)
    return F, np.array(y), np.array(grp), flags, np.array(rts), np.array(key_ok)


def evaluate(X, y, g, n_perm=200, seed=0):
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    from sklearn.model_selection import LeaveOneGroupOut, StratifiedKFold, cross_val_predict
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    classes = np.unique(y)
    if len(classes) < 2 or min((y == c).sum() for c in classes) < 3:
        return None
    clf = make_pipeline(StandardScaler(), LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"))
    if len(np.unique(g)) >= 2:
        cv = list(LeaveOneGroupOut().split(X, y, g))
    else:
        cv = list(StratifiedKFold(n_splits=min(4, min((y == c).sum() for c in classes)), shuffle=True,
                                  random_state=seed).split(X, y))

    def score(yy):
        pred = cross_val_predict(clf, X, yy, cv=cv)
        return float(np.mean([np.mean(pred[yy == c] == c) for c in classes]))   # クラスごとの正解率の平均
    acc = score(y)
    rng = np.random.default_rng(seed)
    null = []
    for _ in range(n_perm):
        yp = y.copy()
        for gg in np.unique(g):
            m = g == gg; yp[m] = rng.permutation(yp[m])
        null.append(score(yp))
    p = (1 + np.sum(np.array(null) >= acc)) / (1 + n_perm)
    return acc, 1.0 / len(classes), float(p), int(len(y))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("prefix", help="data/dir_<日時> (末尾の _eeg.csv は付けない)")
    ap.add_argument("--perm", type=int, default=200)
    a = ap.parse_args()
    t, x, gyro, ev = load(a.prefix)
    fs, eeg, emg, eog = preprocess(t, x)
    F, y, g, flags, rts, key_ok = epochs(t, fs, eeg, emg, eog, gyro, ev)
    clean = np.array([not (f["blink"] or f["emg"] or f["mov"]) for f in flags])
    out = ROOT / "logs" / Path(a.prefix).name
    out.mkdir(parents=True, exist_ok=True)
    lines = []

    def w(s=""):
        print(s, flush=True); lines.append(s)
    w("データ: %s  (fs %.1f Hz, 試行 %d, ブロック %d)" % (a.prefix, fs, len(y), len(np.unique(g))))
    w("試行ごとの混ざり: まばたき %d / 筋電 %d / 頭の動き %d / どれも無し %d" % (
        sum(f["blink"] for f in flags), sum(f["emg"] for f in flags), sum(f["mov"] for f in flags), int(clean.sum())))
    if len(rts):
        w("キー: 合図どおり押せた %d / %d、合図から押すまで 中央値 %.2f 秒" % (
            int(np.sum(key_ok)), len(key_ok), float(np.nanmedian(rts)) if np.isfinite(rts).any() else float("nan")))
    w()
    problems = [
        ("5 択 (4 方向 + 休み)", lambda yy: np.ones(len(yy), bool), lambda yy: yy),
        ("4 方向", lambda yy: np.isin(yy, DIRS), lambda yy: yy),
        ("左 か 右", lambda yy: np.isin(yy, ["左", "右"]), lambda yy: yy),
        ("前 か 後ろ", lambda yy: np.isin(yy, ["前", "後ろ"]), lambda yy: yy),
        ("動く か 休み", lambda yy: np.ones(len(yy), bool), lambda yy: np.where(yy == "休み", "休み", "動く")),
    ]
    sets = [
        ("脳波", lambda m: F["eeg"], lambda m: m),
        ("脳波 (混ざり除く)", lambda m: F["eeg"], lambda m: m & clean),
        ("眼電", lambda m: F["eog"], lambda m: m),
        ("筋電", lambda m: F["emg"], lambda m: m),
        ("頭の動き", lambda m: F["mov"], lambda m: m),
        ("全部", lambda m: np.hstack([F["eeg"], F["eog"], F["emg"], F["mov"]]), lambda m: m),
    ]
    w("正解率 (クラスごとの平均) / でたらめの場合 / p 値 / 試行数   ※ p < 0.05 で「偶然ではなさそう」")
    for pname, sel, relabel in problems:
        w("■ " + pname)
        for sname, getX, mask in sets:
            m = mask(sel(y))
            if m.sum() < 6:
                w("   %-16s 試行が少なすぎる" % sname); continue
            r = evaluate(getX(m)[m], relabel(y)[m], g[m], n_perm=a.perm)
            if r is None:
                w("   %-16s クラスごとの試行が少なすぎる" % sname); continue
            acc, ch, p, n = r
            mark = "  ← 偶然より当たっている" if p < 0.05 else ""
            w("   %-16s %5.1f%% / %4.1f%% / p=%.3f / %d%s" % (sname, 100 * acc, 100 * ch, p, n, mark))
    (out / "analysis.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("書き出し:", out / "analysis.txt")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
