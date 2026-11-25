"""neuro_play.py の録音 (data/play_<日時>_<名前>_*) で、「脳波の窓」と「何秒先のキー」を組にすると当たるかを調べる。

  python tools/lag_scan.py data/play_20261125_1500_yuki data/play_20261125_1511_yuki
  python tools/lag_scan.py data/play_*_yuki --keys W,Space,LMB --perm 30

やること:
  - 0.25 秒ごとに直近 2 秒の脳波から特徴 (neuro_core と同じ: 電極 × θ α β1 β2 の log パワー)
  - 正解を「窓の終わりから L 秒先」までずらす (L = -0.5 … 1.5)。脳波がキーより先に出るなら、L > 0 で当たりが良くなる
  - 押し始め: 「この窓の終わりから 1 秒以内に押し始める」 vs 「前後 2 秒押していない」 も調べる
  - 答え合わせ: 時間で 6 つに分け、学習に使っていない区間で当てる (境目の前後 10 秒は捨てる)。バランス正解率 (でたらめ 50%)
  - 偶然: 正解を時間ごと大きくずらして (60 秒以上) 同じことを --perm 回。これより当たった割合が p 値
  - 「きれい」: まばたき (AF8 の遅い電位)・噛みしめ (耳の筋電)・頭の動き (ジャイロ) が無い窓だけで答え合わせした値
  - 電極の組: 4 つ全部 / AF7 を除く / 耳だけ (TP9 TP10)。使う電極のどれかが緑 (良) でない窓は捨てる (neuro_core.bad_channels)
結果は logs/lagscan_<日時>_<名前>/result.txt
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
from scipy import signal

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
import neuro_core as nc  # noqa: E402

warnings.filterwarnings("ignore")
HOP = nc.HOP_S
LAGS = [-0.5, 0.0, 0.25, 0.5, 0.75, 1.0, 1.5]
CHSETS = {"4つ全部": ["TP9", "AF7", "AF8", "TP10"], "AF7除く": ["TP9", "AF8", "TP10"], "耳だけ": ["TP9", "TP10"]}


def load(prefix: str):
    p = str(prefix)
    rows = []
    with open(p + "_eeg.csv", encoding="utf-8") as f:
        rd = csv.reader(f); head = next(rd)
        idx = [head.index(c) for c in nc.CH]
        for r in rd:
            if len(r) == len(head):
                try:
                    rows.append([float(r[0])] + [float(r[i]) for i in idx])
                except ValueError:
                    pass
    a = np.array(rows)
    gy = []
    imu = Path(p + "_imu.csv")
    if imu.exists():
        with open(imu, encoding="utf-8") as f:
            rd = csv.reader(f); next(rd)
            for r in rd:
                if len(r) == 5 and r[1] == "gyro":
                    try:
                        gy.append([float(r[0]), float(r[2]), float(r[3]), float(r[4])])
                    except ValueError:
                        pass
    ev = []
    for line in open(p + "_events.jsonl", encoding="utf-8"):
        try:
            ev.append(json.loads(line))
        except Exception:
            pass
    return a[:, 0], a[:, 1:], (np.array(gy) if gy else np.zeros((0, 4))), ev


def key_timeline(ev, keys, t_grid):
    """出来事 (keys) から、各時刻に押していたか (n, K) とゲーム中か (n,) を作る。"""
    state = {k: False for k in keys}
    ing = False
    ch = [(e["t"], e) for e in ev if e.get("type") == "keys"]
    out = np.zeros((len(t_grid), len(keys))); g = np.zeros(len(t_grid), bool)
    j = 0
    for i, t in enumerate(t_grid):
        while j < len(ch) and ch[j][0] <= t:
            e = ch[j][1]
            for k in keys:
                if k in e:
                    state[k] = bool(e[k])
            ing = bool(e.get("in_game", ing)); j += 1
        out[i] = [state[k] for k in keys]; g[i] = ing
    return out, g


def build(prefix: str, keys):
    t, x, gy, ev = load(prefix)
    fs = 256.0
    xn = x - np.median(x, axis=0)
    xn = signal.sosfiltfilt(signal.tf2sos(*signal.iirnotch(50.0, 30.0, fs=fs)), xn, axis=0)
    eeg = signal.sosfiltfilt(signal.butter(4, (1, 45), btype="bandpass", fs=fs, output="sos"), xn, axis=0)
    emg = signal.sosfiltfilt(signal.butter(4, (20, 45), btype="bandpass", fs=fs, output="sos"), xn[:, [0, 3]], axis=0)
    eog = signal.sosfiltfilt(signal.butter(2, 6, btype="lowpass", fs=fs, output="sos"), xn[:, 2], axis=0)
    nwin = int(2 * fs)
    ends = np.arange(t[0] + 4.0, t[-1] - 2.0, HOP)
    ie = np.searchsorted(t, ends)
    F, emg_r, eog_m, bad = [], [], [], []
    for i in ie:
        seg = eeg[i - nwin:i]
        bad.append(nc.bad_channels(x[i - nwin:i], seg))      # 本番と同じ判定 (緑以外は不可)
        f, p = signal.welch(seg, fs=fs, nperseg=256, axis=0)
        F.append(np.concatenate([np.log10(p[(f >= lo) & (f < hi)].mean(axis=0) + 1e-12) for _, lo, hi in nc.BANDS]))
        emg_r.append(np.sqrt(np.mean(emg[i - nwin:i] ** 2, axis=0)).max())
        eog_m.append(np.abs(eog[i - nwin:i]).max())
    F = np.array(F); emg_r = np.array(emg_r); eog_m = np.array(eog_m); bad = np.array(bad)
    # 時刻のずれ (窓が実際の時間に沿っているか): サンプルの抜けがある窓は捨てる
    gap_ok = np.array([(t[i - 1] - t[i - nwin]) < 2.3 for i in ie])
    head = np.zeros(len(ends), bool)
    if len(gy):
        med = np.median(gy[:, 1:], axis=0)
        fast = np.abs(gy[:, 1:] - med).max(axis=1) > 25.0
        tf = gy[fast, 0]
        for k, te in enumerate(ends):
            a, b = np.searchsorted(tf, [te - 2.0, te])
            head[k] = b > a
    clean = (emg_r < 3 * np.median(emg_r)) & (eog_m < max(100.0, 4 * np.median(eog_m))) & ~head
    # キー: 0.05 秒刻みで作り、窓ごと・ずれごとに「直前 1 秒の半分以上押していたか」
    fine = np.arange(ends[0] - 3.0, ends[-1] + 3.0, 0.05)
    kk, ing = key_timeline(ev, keys, fine)
    return dict(t=ends, F=F, clean=clean & gap_ok, ok=gap_ok, bad=bad, fine=fine, kk=kk, ing=ing, name=Path(prefix).name)


def labels(d, lag):
    """ずれ lag の正解 (n, K) と、使える窓 (ゲーム中: 窓の 2 秒と正解の 1 秒の間ずっと)。"""
    fine, kk, ing = d["fine"], d["kk"], d["ing"]
    Y = np.zeros((len(d["t"]), kk.shape[1])); V = np.zeros(len(d["t"]), bool)
    for i, te in enumerate(d["t"]):
        a, b = np.searchsorted(fine, [te + lag - 1.0, te + lag])
        Y[i] = kk[a:b].mean(axis=0) >= 0.5
        lo, hi = np.searchsorted(fine, [min(te - 2.0, te + lag - 1.0), max(te, te + lag)])
        V[i] = ing[lo:hi].all() and d["ok"][i]
    return Y, V


def onset_labels(d, k, lead):
    """押し始めの先読み: 窓の終わりから [lead, lead+1] 秒の間に押し始める = 1、前後 2 秒押していない = 0、ほかは使わない。"""
    fine, kk, ing = d["fine"], d["kk"][:, k], d["ing"]
    on = fine[1:][(kk[1:] > 0) & (kk[:-1] == 0)]
    y = np.full(len(d["t"]), -1.0)
    for i, te in enumerate(d["t"]):
        a, b = np.searchsorted(fine, [te - 2.0, te + 2.0 + lead])
        if not ing[a:b].all() or not d["ok"][i]:
            continue
        if np.any((on > te + lead) & (on <= te + lead + 1.0)) and kk[np.searchsorted(fine, te)] == 0:
            y[i] = 1
        elif kk[a:b].max() == 0:
            y[i] = 0
    return y


def cv_score(X, y, t, clean, n_perm, rng, blocks=6, guard=10.0):
    """時間で分けた交差検証のバランス正解率 (全部の窓 / きれいな窓) と、正解を時間ごとずらした偶然。"""
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    if (y == 1).sum() < 20 or (y == 0).sum() < 20:
        return None
    edges = np.quantile(t, np.linspace(0, 1, blocks + 1))
    fold = np.clip(np.searchsorted(edges, t, side="right") - 1, 0, blocks - 1)

    def run(yy):
        pred = np.full(len(yy), -1)
        for b in range(blocks):
            te = fold == b
            lo, hi = t[te].min() - guard, t[te].max() + guard
            tr = ~te & ((t < lo) | (t > hi))
            if len(np.unique(yy[tr])) < 2 or te.sum() == 0:
                continue
            m = make_pipeline(StandardScaler(), LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto", priors=[0.5, 0.5]))
            m.fit(X[tr], yy[tr])
            pred[te] = m.predict(X[te])
        def bacc(mask):
            mk = mask & (pred >= 0)
            p1, p0 = mk & (yy == 1), mk & (yy == 0)
            if p1.sum() < 5 or p0.sum() < 5:
                return np.nan
            return 0.5 * ((pred[p1] == 1).mean() + (pred[p0] == 0).mean())
        return bacc(np.ones(len(yy), bool)), bacc(clean)

    real = run(y)
    nulls = []
    n = len(y)
    for _ in range(n_perm):
        s = int(rng.integers(int(60 / HOP), max(int(60 / HOP) + 1, n - int(60 / HOP))))
        nulls.append(run(np.roll(y, s)))
    nulls = np.array(nulls) if nulls else np.zeros((0, 2))
    res = {"all": real[0], "clean": real[1], "pos": int((y == 1).sum()), "neg": int((y == 0).sum())}
    for j, key in enumerate(("all", "clean")):
        v = nulls[:, j][np.isfinite(nulls[:, j])] if len(nulls) else np.array([])
        res[key + "_null"] = float(np.mean(v)) if len(v) else np.nan
        res[key + "_p"] = float((np.sum(v >= res[key]) + 1) / (len(v) + 1)) if len(v) and np.isfinite(res[key]) else np.nan
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("prefixes", nargs="+")
    ap.add_argument("--keys", default="W,S,A,D,Space,LMB")
    ap.add_argument("--perm", type=int, default=30)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    keys = a.keys.split(",")
    prefixes = sorted({p.replace("_eeg.csv", "").replace("_events.jsonl", "") for p in a.prefixes})
    person = prefixes[0].rsplit("_", 1)[-1]
    out = Path(a.out) if a.out else ROOT / "logs" / ("lagscan_%s_%s" % (time.strftime("%Y%m%d_%H%M"), person))
    out.mkdir(parents=True, exist_ok=True)
    lines = []

    def w(s=""):
        print(s, flush=True); lines.append(s)

    t0 = time.time()
    ds = [build(p, keys) for p in prefixes]
    for d in ds:
        w("%s: 窓 %d (%.1f 分)  きれい %.0f%%  緑でない %s" % (d["name"], len(d["t"]), len(d["t"]) * HOP / 60, 100 * d["clean"].mean(),
            " ".join("%s %.0f%%" % (c, 100 * d["bad"][:, j].mean()) for j, c in enumerate(nc.CH))))
    # 録音をつなぐ (時刻はそのまま。録音の間は交差検証の境目で切れる)
    T = np.concatenate([d["t"] for d in ds]); F = np.vstack([d["F"] for d in ds]); C = np.concatenate([d["clean"] for d in ds])
    B = np.vstack([d["bad"] for d in ds])
    rng = np.random.default_rng(0)
    w("")
    w("バランス正解率 (でたらめ 50%)。全部 = ゲーム中の窓すべて / きれい = まばたき・噛みしめ・頭の動き無し。")
    w("[偶然 平均, p 値] は正解を時間ごと 60 秒以上ずらして %d 回やった結果。p < 0.05 で偶然より当たっている。" % a.perm)
    best = []
    lab_cache = {}
    for lag in LAGS:
        Ys, Vs = zip(*[labels(d, lag) for d in ds])
        lab_cache[lag] = (np.vstack(Ys), np.concatenate(Vs))
    on_cache = {(ki, lead): np.concatenate([onset_labels(d, ki, lead) for d in ds])
                for ki in range(len(keys)) for lead in (0.0, 0.5, 1.0)}
    for cs_name, chans in CHSETS.items():
        cols = [i for i, fn in enumerate(nc.feature_names(nc.CH)) if fn.split("_")[0] in chans]
        X = F[:, cols]
        good = ~B[:, [nc.CH.index(c) for c in chans]].any(axis=1)     # 使う電極がすべて接触良好の窓だけ
        w(""); w("=== 電極: %s (%s)  接触良好の窓 %.0f%% ===" % (cs_name, "+".join(chans), 100 * good.mean()))
        w("押している状態 (正解 = 窓の終わりから L 秒先までの 1 秒で半分以上押していた)")
        for ki, k in enumerate(keys):
            row = []
            for lag in LAGS:
                Yall, v = lab_cache[lag]
                y = Yall[:, ki]
                v = v & good
                r = cv_score(X[v], y[v], T[v], C[v], a.perm, rng)
                row.append((lag, r))
                if r:
                    best.append((r["clean_p"] if np.isfinite(r["clean_p"]) else 1.0, cs_name, k, "状態", lag, r))
            if not any(r for _, r in row):
                w("  %-6s 押した窓が少なすぎる" % k); continue
            w("  %-6s " % k + "  ".join(
                "L%+.2f %s" % (lag, ("全%2.0f[%2.0f,p%.2f] き%2.0f[%2.0f,p%.2f]" % (
                    100 * r["all"], 100 * r["all_null"], r["all_p"], 100 * np.nan_to_num(r["clean"]),
                    100 * np.nan_to_num(r["clean_null"]), np.nan_to_num(r["clean_p"], nan=1))) if r else "--")
                for lag, r in row))
        w("押し始めの先読み (正解 = 窓の終わりから [L, L+1] 秒に押し始める / 前後 2 秒押していない)")
        for ki, k in enumerate(keys):
            parts = []
            for lead in (0.0, 0.5, 1.0):
                y = on_cache[(ki, lead)]
                m = (y >= 0) & good
                r = cv_score(X[m], y[m], T[m], C[m], a.perm, rng)
                parts.append("L%+.1f %s" % (lead, ("全%2.0f[%2.0f,p%.2f] 押%d" % (100 * r["all"], 100 * r["all_null"], r["all_p"], r["pos"])) if r else "--"))
                if r:
                    best.append((r["all_p"], cs_name, k, "押し始め", lead, r))
            w("  %-6s " % k + "  ".join(parts))
    w("")
    w("p 値の小さい順 (上位 8)。たくさん試しているので、p < 0.05 が 1 つ 2 つあるだけでは偶然でも出る:")
    for p_, cs, k, kind, lag, r in sorted(best, key=lambda z: z[0])[:8]:
        w("  p=%.3f  %s  %-5s %s L%+.2f  全 %.0f%% (偶然 %.0f%%)  きれい %s" % (
            p_, cs, k, kind, lag, 100 * r["all"], 100 * r["all_null"],
            "%.0f%%" % (100 * r["clean"]) if np.isfinite(r["clean"]) else "--"))
    n_tests = len(best)
    w("試した組み合わせ %d 個。全部偶然でも p < 0.05 は約 %.0f 個出る。" % (n_tests, 0.05 * n_tests))
    w("(%.0f 秒)" % (time.time() - t0))
    (out / "result.txt").write_text("\n".join(lines), encoding="utf-8")
    print("→", out / "result.txt")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
