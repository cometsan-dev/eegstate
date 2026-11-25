"""キーを押した瞬間の前後の脳波を切り出して、「押す / 押さない」を当てられるか調べる (neuro_play.py の録音を使う)。

  python tools/event_decode.py data/play_20261125_1500_yuki data/play_20261125_1511_yuki data/play_20261125_1550_yuki
  python tools/event_decode.py data/play_*_yuki --keys LMB --no-nn         # NN なしで速く

切り出し (押した瞬間 = 0 秒):
  全体   : -2.0 〜 +0.5 秒 (押した後の反応も入る)
  押す前 : -2.0 〜 -0.2 秒 (操作に使えるのはこちら。押す前に分からないといけない)
  押した : その操作を 1 秒以上押していなかったところから押し始めた瞬間 (ゲーム中)
対照 (押していない時間、押した回数と同じ数):
  離れた : ゲーム中で、前後 2 秒その操作を押し始めていない時間 (どこからでも)
  近い   : 押した瞬間の 3〜6 秒前後で、前後 2 秒押し始めていない時間 (同じ戦闘の中。緊張・興奮の違いで当てるのを防ぐ)
学習器:
  帯域   : θ α β1 β2 の log パワー × 電極 (neuro_play と同じ考え方) + 正則化つき線形判別
  波形   : 0.5〜30 Hz の波形を 32 Hz に間引いてそのまま並べる + 正則化つき線形判別 (事象関連電位の定番)
  EEGNet : 脳波用の小型の畳み込み NN (Lawhern 2018)。128 Hz の波形から直接学ぶ (PyTorch、GPU があれば使う)
  目筋頭 : 比較用。脳波ではなく、ジャイロ (頭の動き)・20〜45 Hz の筋電の大きさ・おでこの 4 Hz 以下 (目) だけで学ぶ。
           これと同じくらい当たるなら、目・筋肉・頭の動きで当たっている
電極: 耳だけ / AF7 除く / 4 つ全部。使う電極がすべて緑 (neuro_core.contact_level) の切り出しだけ使う。
答え合わせ: 時間で 6 つに分けて、学習に使っていない区間で当てる (境目の前後 5 秒は学習から外す)。
  バランス正解率 (でたらめ 50%) と AUC (でたらめ 0.5)。偶然: 正解を区間の中で並べ替えて同じことを --perm 回 → p 値
結果は logs/eventdecode_<日時>_<名前>/result.txt
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
from scipy import signal

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
import lag_scan as ls  # noqa: E402
import neuro_core as nc  # noqa: E402

warnings.filterwarnings("ignore")
FS = 256.0
PRE, POST = 2.0, 0.5
WINDOWS = {"全体": (-2.0, 0.5), "押す前": (-2.0, -0.2)}
CHSETS = {"耳だけ": ["TP9", "TP10"], "AF7除く": ["TP9", "AF8", "TP10"], "4つ全部": ["TP9", "AF7", "AF8", "TP10"]}


# ----------------------------------------------------------------------------
# 録音 → 切り出し
# ----------------------------------------------------------------------------
def key_changes(ev, key):
    """(時刻, 押した/離した, ゲーム中) の並び。"""
    out = []
    for e in ev:
        if e.get("type") == "keys" and key in e:
            out.append((float(e["t"]), bool(e[key]), bool(e.get("in_game", False))))
    return out


def in_game_fn(ev):
    ts = [(float(e["t"]), bool(e.get("in_game", False))) for e in ev if e.get("type") == "keys"]
    T = np.array([a for a, _ in ts]); G = np.array([b for _, b in ts])

    def ok(a, b):
        """[a, b] の間ずっとゲーム中だったか (キーの出来事に付いている in_game から推定)。"""
        if len(T) == 0:
            return False
        i0 = np.searchsorted(T, a, side="right") - 1
        i1 = np.searchsorted(T, b, side="right")
        if i0 < 0:
            return False
        return bool(G[i0:i1].all())
    return ok


def build(prefix: str, keys, rng):
    t, x, gy, ev = ls.load(prefix)
    xc = x - np.median(x, axis=0)
    xn = signal.sosfiltfilt(signal.tf2sos(*signal.iirnotch(50.0, 30.0, fs=FS)), xc, axis=0)
    wav = signal.sosfiltfilt(signal.butter(4, (0.5, 30), btype="bandpass", fs=FS, output="sos"), xn, axis=0)
    f145 = signal.sosfiltfilt(signal.butter(4, (1, 45), btype="bandpass", fs=FS, output="sos"), xn, axis=0)
    emg = np.abs(signal.sosfiltfilt(signal.butter(4, (20, 45), btype="bandpass", fs=FS, output="sos"), xn, axis=0))
    eog = signal.sosfiltfilt(signal.butter(2, 4, btype="lowpass", fs=FS, output="sos"), xn[:, [1, 2]], axis=0)
    gmag = np.zeros(len(t))
    if len(gy):
        g = gy[:, 1:] - np.median(gy[:, 1:], axis=0)
        gmag = np.interp(t, gy[:, 0], np.linalg.norm(g, axis=1))
    ing = in_game_fn(ev)
    n = int((PRE + POST) * FS)

    def cut(t0):
        i = int(np.searchsorted(t, t0 - PRE))
        if i < 0 or i + n >= len(t):
            return None
        if abs((t[i + n - 1] - t[i]) - (PRE + POST)) > 0.1:      # 抜けがある
            return None
        sl = slice(i, i + n)
        f32 = np.float32                                            # メモリを節約
        return dict(wav=wav[sl].T.astype(f32), f145=f145[sl].T.astype(f32), raw=xc[sl].T.astype(f32),
                    emg=emg[sl].T.astype(f32), eog=eog[sl].T.astype(f32), gyro=gmag[sl].astype(f32))

    out = {}
    for k in keys:
        ch = key_changes(ev, k)
        downs = [(tt, g) for tt, d, g in ch if d]
        ups = [tt for tt, d, _ in ch if not d]
        all_downs = np.array([tt for tt, _ in downs])

        def held(a, b):
            """[a, b) の間に k を押していた時間があるか。"""
            st = False
            for tt, d, _ in ch:
                if tt >= b:
                    break
                if tt < a:
                    st = d
                elif d:
                    return True
            return st
        ev_t = []
        for tt, g in downs:
            if not held(tt - 1.0, tt - 1e-3) and ing(tt - PRE, tt + POST):
                ev_t.append(tt)
        ev_t = np.array(ev_t)

        def free(c):
            return (not np.any(np.abs(all_downs - c) < 2.0)) and (not held(c - PRE, c + POST)) and ing(c - PRE, c + POST)
        far = []
        lo, hi = t[0] + PRE + 1, t[-1] - POST - 1
        tries = 0
        while len(far) < len(ev_t) and tries < 50 * max(1, len(ev_t)):
            c = rng.uniform(lo, hi); tries += 1
            if free(c):
                far.append(c)
        near = []
        for tt in ev_t:
            for _ in range(20):
                c = tt + rng.choice([-1, 1]) * rng.uniform(3.0, 6.0)
                if lo < c < hi and free(c):
                    near.append(c); break
        rec = {"ev": [], "far": [], "near": []}
        for name, ts in (("ev", ev_t), ("far", far), ("near", near)):
            for c in ts:
                e = cut(c)
                if e is not None:
                    e["t"] = float(c)
                    rec[name].append(e)
        out[k] = rec
    return out, Path(prefix).name


# ----------------------------------------------------------------------------
# 特徴
# ----------------------------------------------------------------------------
def tsel(win):
    a, b = win
    return slice(int((a + PRE) * FS), int((b + PRE) * FS))


def green(e, chans, win):
    idx = [nc.CH.index(c) for c in chans]
    s = tsel(win)
    lv = nc.contact_level(e["raw"][idx, s].T, e["f145"][idx, s].T)
    return bool(np.all(lv == 0))


def feat_band(e, chans, win):
    idx = [nc.CH.index(c) for c in chans]
    seg = e["f145"][idx, tsel(win)][:, -int(1.8 * FS):]
    f, p = signal.welch(seg, fs=FS, nperseg=256, axis=1)
    return np.concatenate([np.log10(p[:, (f >= lo) & (f < hi)].mean(axis=1) + 1e-12) for _, lo, hi in nc.BANDS])


def bins(v, k):
    n = v.shape[-1] // k * k
    return v[..., :n].reshape(*v.shape[:-1], -1, k).mean(axis=-1)


def feat_wave(e, chans, win):
    idx = [nc.CH.index(c) for c in chans]
    seg = e["wav"][idx, tsel(win)]
    seg = seg - seg[:, : int(0.3 * FS)].mean(axis=1, keepdims=True)      # 最初の 0.3 秒を基準に
    return bins(seg, 8).ravel()                                           # 32 Hz


def feat_art(e, win):
    s = tsel(win)
    return np.concatenate([bins(e["gyro"][s], 64), bins(e["emg"][:, s], 64).ravel(), bins(e["eog"][:, s], 32).ravel()])


def nn_input(e, chans, win):
    idx = [nc.CH.index(c) for c in chans]
    return e["wav"][idx, tsel(win)][:, ::2]                               # 128 Hz


# ----------------------------------------------------------------------------
# 答え合わせ
# ----------------------------------------------------------------------------
def folds_of(t, k=6):
    edges = np.quantile(t, np.linspace(0, 1, k + 1))
    return np.clip(np.searchsorted(edges, t, side="right") - 1, 0, k - 1)


def bacc_auc(y, s):
    from sklearn.metrics import roc_auc_score
    pred = (s > 0.5).astype(int)
    ba = 0.5 * ((pred[y == 1] == 1).mean() + (pred[y == 0] == 0).mean())
    try:
        auc = roc_auc_score(y, s)
    except ValueError:
        auc = np.nan
    return float(ba), float(auc)


def cv_lda(X, y, t, guard=5.0):
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    fo = folds_of(t)
    s = np.full(len(y), np.nan)
    for b in range(fo.max() + 1):
        te = fo == b
        lo, hi = t[te].min() - guard, t[te].max() + guard
        tr = ~te & ((t < lo) | (t > hi))
        if len(np.unique(y[tr])) < 2:
            continue
        m = make_pipeline(StandardScaler(), LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto", priors=[0.5, 0.5]))
        m.fit(X[tr], y[tr])
        s[te] = m.predict_proba(X[te])[:, 1]
    ok = np.isfinite(s)
    return bacc_auc(y[ok], s[ok])


def perm_test(fn, X, y, t, n_perm, rng):
    real = fn(X, y, t)
    fo = folds_of(t)
    nulls = []
    for _ in range(n_perm):
        yp = y.copy()
        for b in range(fo.max() + 1):
            m = fo == b
            yp[m] = rng.permutation(yp[m])
        nulls.append(fn(X, yp, t))
    nulls = np.array(nulls) if nulls else np.zeros((0, 2))
    p = float((np.sum(nulls[:, 1] >= real[1]) + 1) / (len(nulls) + 1)) if len(nulls) else np.nan
    return {"bacc": real[0], "auc": real[1], "null_auc": float(np.mean(nulls[:, 1])) if len(nulls) else np.nan, "p": p}


# ---- EEGNet -----------------------------------------------------------------
def make_eegnet(C, T):
    import torch.nn as nn

    class EEGNet(nn.Module):
        def __init__(self):
            super().__init__()
            F1, D, F2 = 8, 2, 16
            self.b1 = nn.Sequential(
                nn.Conv2d(1, F1, (1, 64), padding=(0, 32), bias=False), nn.BatchNorm2d(F1),
                nn.Conv2d(F1, F1 * D, (C, 1), groups=F1, bias=False), nn.BatchNorm2d(F1 * D), nn.ELU(),
                nn.AvgPool2d((1, 4)), nn.Dropout(0.5),
                nn.Conv2d(F1 * D, F1 * D, (1, 16), padding=(0, 8), groups=F1 * D, bias=False),
                nn.Conv2d(F1 * D, F2, 1, bias=False), nn.BatchNorm2d(F2), nn.ELU(),
                nn.AvgPool2d((1, 8)), nn.Dropout(0.5))
            import torch
            with torch.no_grad():
                n = self.b1(torch.zeros(1, 1, C, T)).numel()
            self.fc = nn.Linear(n, 1)

        def forward(self, x):
            return self.fc(self.b1(x).flatten(1)).squeeze(1)
    return EEGNet()


def cv_eegnet(X, y, t, guard=5.0, epochs=80, seed=0):
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    fo = folds_of(t)
    s = np.full(len(y), np.nan)
    for b in range(fo.max() + 1):
        te = fo == b
        lo, hi = t[te].min() - guard, t[te].max() + guard
        tr = np.flatnonzero(~te & ((t < lo) | (t > hi)))
        if len(np.unique(y[tr])) < 2:
            continue
        g = np.random.default_rng(seed + b)
        g.shuffle(tr)
        nv = max(8, len(tr) // 6)
        va, tr = tr[:nv], tr[nv:]
        mu = X[tr].mean(axis=(0, 2), keepdims=True); sd = X[tr].std(axis=(0, 2), keepdims=True) + 1e-6
        Z = np.clip((X - mu) / sd, -6, 6).astype(np.float32)
        torch.manual_seed(seed + b)
        net = make_eegnet(X.shape[1], X.shape[2]).to(dev)
        opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-3)
        Xt = torch.tensor(Z[:, None], device=dev); Yt = torch.tensor(y.astype(np.float32), device=dev)
        pw = torch.tensor(float((y[tr] == 0).sum()) / max(1, (y[tr] == 1).sum()), device=dev)
        lossf = torch.nn.BCEWithLogitsLoss(pos_weight=pw)
        best, best_state, bad = 1e9, None, 0
        for ep in range(epochs):
            net.train()
            perm = g.permutation(tr)
            for i in range(0, len(perm), 64):
                bi = torch.tensor(perm[i:i + 64], device=dev)
                xb = Xt[bi]
                sh = int(g.integers(-8, 9))                      # 少しずらす (水増し)
                xb = torch.roll(xb, sh, dims=3)
                opt.zero_grad(); lossf(net(xb), Yt[bi]).backward(); opt.step()
            net.eval()
            with torch.no_grad():
                vl = float(lossf(net(Xt[torch.tensor(va, device=dev)]), Yt[torch.tensor(va, device=dev)]))
            if vl < best - 1e-4:
                best, bad = vl, 0
                best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
            else:
                bad += 1
                if bad >= 15:
                    break
        net.load_state_dict(best_state)
        net.eval()
        with torch.no_grad():
            s[te] = torch.sigmoid(net(Xt[torch.tensor(np.flatnonzero(te), device=dev)])).cpu().numpy()
    ok = np.isfinite(s)
    return bacc_auc(y[ok], s[ok])


# ----------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("prefixes", nargs="+")
    ap.add_argument("--keys", default="LMB,W,Space")
    ap.add_argument("--perm", type=int, default=100, help="線形判別の偶然の回数")
    ap.add_argument("--nn-perm", type=int, default=5, help="EEGNet の偶然の回数 (AUC が 0.55 を超えた時だけ)")
    ap.add_argument("--no-nn", action="store_true")
    ap.add_argument("--min-events", type=int, default=40)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    keys = a.keys.split(",")
    prefixes = sorted({p.replace("_eeg.csv", "").replace("_events.jsonl", "").replace("_imu.csv", "") for p in a.prefixes})
    person = prefixes[0].rsplit("_", 1)[-1]
    out = Path(a.out) if a.out else ROOT / "logs" / ("eventdecode_%s_%s" % (time.strftime("%Y%m%d_%H%M"), person))
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    use_nn = not a.no_nn
    if use_nn:
        try:
            import torch
            print("EEGNet: torch %s、%s" % (torch.__version__, torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"), flush=True)
        except ImportError:
            print("PyTorch が無いので EEGNet は飛ばす", flush=True); use_nn = False
    lines = []
    results = []

    def w(s=""):
        print(s, flush=True); lines.append(s)

    t0 = time.time()
    data = {k: {"ev": [], "far": [], "near": []} for k in keys}
    for p in prefixes:
        d, name = build(p, keys, rng)
        w("%s: " % name + "  ".join("%s 押%d 離れ%d 近%d" % (k, len(d[k]["ev"]), len(d[k]["far"]), len(d[k]["near"])) for k in keys))
        for k in keys:
            for c in ("ev", "far", "near"):
                data[k][c] += d[k][c]
    w("")
    w("数字: バランス正解率% / AUC [偶然の AUC, p 値]。でたらめ = 50% / 0.50。p < 0.05 で偶然より当たっている")
    w("目筋頭 = 脳波ではなく、頭の動き・筋電・目だけで学んだもの。脳波の学習器がこれを上回っていないなら、目・筋肉・頭で当たっている")
    for k in keys:
        for ctrl, cname in (("far", "離れた対照"), ("near", "近い対照 (同じ戦闘の中)")):
            for wname, win in WINDOWS.items():
                ev_e, ct_e = data[k]["ev"], data[k][ctrl]
                w("")
                w("=== %s  押した %d vs %s %d  切り出し %s (%+.1f〜%+.1f 秒) ===" % (k, len(ev_e), cname, len(ct_e), wname, *win))
                allE = ev_e + ct_e
                yall = np.r_[np.ones(len(ev_e)), np.zeros(len(ct_e))].astype(int)
                tall = np.array([e["t"] for e in allE])
                if len(ev_e) < a.min_events or len(ct_e) < a.min_events:
                    w("  数が少なすぎる"); continue
                Xa = np.array([feat_art(e, win) for e in allE])
                r = perm_test(cv_lda, Xa, yall, tall, a.perm, rng)
                w("  %-8s %-10s %s" % ("目筋頭", "(全員)", fmt(r)))
                results.append(dict(key=k, ctrl=ctrl, win=wname, chans="-", model="目筋頭", n=len(allE), **r))
                for cs, chans in CHSETS.items():
                    m = np.array([green(e, chans, win) for e in allE])
                    y, tt = yall[m], tall[m]
                    E = [e for e, ok in zip(allE, m) if ok]
                    if (y == 1).sum() < a.min_events or (y == 0).sum() < a.min_events:
                        w("  %-10s 緑の切り出しが少なすぎる (押 %d / 対照 %d)" % (cs, (y == 1).sum(), (y == 0).sum())); continue
                    for mname, fn in (("帯域", feat_band), ("波形", feat_wave)):
                        X = np.array([fn(e, chans, win) for e in E])
                        r = perm_test(cv_lda, X, y, tt, a.perm, rng)
                        w("  %-8s %-10s %s  (緑 %d)" % (mname, cs, fmt(r), len(y)))
                        results.append(dict(key=k, ctrl=ctrl, win=wname, chans=cs, model=mname, n=len(y), **r))
                    if use_nn and cs != "4つ全部":
                        X = np.array([nn_input(e, chans, win) for e in E]).astype(np.float32)
                        real = cv_eegnet(X, y, tt)
                        r = {"bacc": real[0], "auc": real[1], "null_auc": np.nan, "p": np.nan}
                        if real[1] > 0.55 and a.nn_perm > 0:
                            r = perm_test(cv_eegnet, X, y, tt, a.nn_perm, rng)
                        w("  %-8s %-10s %s" % ("EEGNet", cs, fmt(r)))
                        results.append(dict(key=k, ctrl=ctrl, win=wname, chans=cs, model="EEGNet", n=len(y), **r))
                (out / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    w("")
    sig = [r for r in results if np.isfinite(r["p"]) and r["p"] < 0.05]
    w("p < 0.05: %d 個 / 試した %d 個 (全部偶然でも 約 %.0f 個は出る)" % (len(sig), len(results), 0.05 * len(results)))
    for r in sorted(sig, key=lambda r: r["p"])[:15]:
        w("  %s %s %s %s %s: AUC %.2f (偶然 %.2f) p=%.3f" % (r["key"], r["ctrl"], r["win"], r["chans"], r["model"], r["auc"], r["null_auc"], r["p"]))
    w("(%.0f 秒)" % (time.time() - t0))
    (out / "result.txt").write_text("\n".join(lines), encoding="utf-8")
    print("→", out / "result.txt")
    return 0


def fmt(r):
    return "%4.0f%% / %.2f [%s, p=%s]" % (100 * r["bacc"], r["auc"],
                                         "%.2f" % r["null_auc"] if np.isfinite(r["null_auc"]) else "--",
                                         "%.3f" % r["p"] if np.isfinite(r["p"]) else "--")


if __name__ == "__main__":
    raise SystemExit(main())
