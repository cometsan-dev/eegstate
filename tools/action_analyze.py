"""action_cues.py で録った「額の動作」のデータで、どの動作がはっきり見分けられるかを調べる。

  python tools/action_analyze.py data/act_20261206_1500_wai        # 末尾の _eeg.csv などは付けない

出すもの (logs/<データ名>/ に書く):
  analysis.txt   1. 各動作 と 休み を見分けられるか (= その動作が額の信号に出ているか)
                 2. 全部の動作をまとめて当てたときの正解率と、取り違えやすい組
                 3. 見分けやすい組み合わせ (休み + 動作を 1 つずつ足していったときの正解率)
  waveforms.png  動作ごとの額の平均波形 (眼電 AF7/AF8) と筋電の強さ。目で見て分かりやすいかを確かめる用

手がかり: 額 = AF7/AF8 の眼電 (6 Hz 以下) と筋電 (20〜45 Hz) と α (8〜13 Hz)。
          比べのために 全 4ch (耳 TP9/TP10 も入れる) と 頭の動き (ジャイロ) も出す。
答え合わせ: ブロックごとに分け、学習に使っていないブロックで当てる。
ここで見ているのは眼電・筋電で、脳波ではない (目を閉じたときの α だけは脳波)。
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
import warnings
from pathlib import Path

import numpy as np
from scipy import signal

sys.path.insert(0, str(Path(__file__).resolve().parent))
import direction_analyze as D  # noqa: E402  (読み込みと前処理を使い回す)

ROOT = Path(__file__).resolve().parent.parent
warnings.filterwarnings("ignore")
WIN = (0.3, 3.0)      # 合図からこの区間 (声を聞いて動くまでの遅れを見込む)
PRE = (-0.5, 0.0)     # 基準 (合図の直前、＋ を見ている)
REST = "休み"
MARK = ["○", "△", "✕"]

FEAT_NAMES = (
    ["%s %s" % (s, k) for s in ("AF7", "AF8", "右−左") for k in ("最大", "最小", "平均", "終わりの平均")]
    + ["筋電 AF7", "筋電 AF8", "α AF7", "α AF8"]
    + ["右−左 最初の振れ", "額平均 最初の振れ"]                   # ここまで 額 (18)
    + ["筋電 TP9", "筋電 TP10", "α TP9", "α TP10"]               # 耳 (4)
    + ["ジャイロ x", "ジャイロ y", "ジャイロ z"]                  # 頭の動き (3)
)
SETS = {"額 (AF7/AF8)": slice(0, 18), "全 4ch": slice(0, 22), "頭の動き": slice(22, 25)}
MOV = SETS["頭の動き"]


def first_swing(s: np.ndarray, fs: float) -> float:
    """最初に大きく振れたときの値 (符号つき)。左を見て戻すと両向きに振れるので、最初の向きで左右を分ける。"""
    a = np.abs(s)
    if a.max() < 1e-9:
        return 0.0
    i = int(np.argmax(a > max(15.0, 0.5 * a.max())))
    j = i + int(np.argmax(a[i:i + int(0.4 * fs)]))
    return float(s[j])


def _logpow(x, fs, lo, hi):
    f, p = signal.welch(x, fs=fs, nperseg=min(256, len(x)), axis=0)
    return np.log10(p[(f >= lo) & (f < hi)].mean(axis=0) + 1e-12)


def trials(t, fs, eeg, emg, eog, gyro, ev):
    """試行ごとの特徴・答え・ブロック、と平均波形用の切り出し。"""
    cues = [e for e in ev if e["type"] == "cue"]
    X, y, g, waves = [], [], [], []
    skipped = {"✕": 0, "欠け": 0}
    n_w = int(fs * 3.5)
    for c in cues:
        t0 = c["wall"]
        q = c.get("q")                       # 合図の直前 2 秒の接触 (action_cues.py が記録。古い録音には無い)
        if q and (q[1] == 2 or q[2] == 2):   # 額の電極が浮いていた試行は使わない
            skipped["✕"] += 1
            continue
        i0, i1 = np.searchsorted(t, [t0 + WIN[0], t0 + WIN[1]])
        j0, j1 = np.searchsorted(t, [t0 + PRE[0], t0 + PRE[1]])
        if i1 - i0 < int(fs * (WIN[1] - WIN[0]) * 0.9) or j1 - j0 < int(fs * 0.4):
            skipped["欠け"] += 1
            continue
        base = eog[j0:j1].mean(axis=0)
        e = eog[i0:i1] - base                                # AF7, AF8
        sig = np.c_[e, e[:, 1] - e[:, 0]]                    # AF7, AF8, 右−左
        tail = sig[-int(fs * 0.5):]
        f = []
        for k in range(3):
            f += [sig[:, k].max(), sig[:, k].min(), sig[:, k].mean(), tail[:, k].mean()]
        em = np.log10((emg[i0:i1] ** 2).mean(axis=0) + 1e-12) - np.log10((emg[j0:j1] ** 2).mean(axis=0) + 1e-12)
        al = _logpow(eeg[i0:i1], fs, 8, 13)
        f += [em[1], em[2], al[1], al[2], first_swing(sig[:, 2], fs), first_swing(e.mean(axis=1), fs),
              em[0], em[3], al[0], al[3]]
        if len(gyro):
            gg = gyro[(gyro[:, 0] >= t0 + WIN[0]) & (gyro[:, 0] < t0 + WIN[1]), 1:]
            f += list(np.abs(gg - np.median(gyro[:, 1:], axis=0)).mean(axis=0)) if len(gg) else [0, 0, 0]
        else:
            f += [0, 0, 0]
        X.append(f); y.append(c["cls"]); g.append(c.get("block", 0))
        k0 = j0
        w_eog = eog[k0:k0 + n_w] - base
        w_emg = np.sqrt(signal.sosfiltfilt(signal.butter(2, 4, fs=fs, output="sos"),
                                           emg[k0:k0 + n_w, 1:3] ** 2, axis=0).clip(0))
        if len(w_eog) == n_w:
            waves.append((c["cls"], w_eog, w_emg))
    return np.array(X, float), np.array(y), np.array(g), waves, skipped


def _clf():
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(StandardScaler(), LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"))


def predict(X, y, g):
    """ブロックをまたいだ答え合わせの予測。クラスごとの試行が足りなければ None。"""
    from sklearn.model_selection import LeaveOneGroupOut, StratifiedKFold, cross_val_predict
    classes = np.unique(y)
    if len(classes) < 2 or min((y == c).sum() for c in classes) < 3:
        return None
    ok_groups = len(np.unique(g)) >= 2 and all(len(np.unique(y[g != gg])) == len(classes) for gg in np.unique(g))
    if ok_groups:
        cv = list(LeaveOneGroupOut().split(X, y, g))
    else:
        cv = list(StratifiedKFold(n_splits=min(4, min((y == c).sum() for c in classes)), shuffle=True,
                                  random_state=0).split(X, y))
    return cross_val_predict(_clf(), X, y, cv=cv)


def recalls(y, pred):
    return {c: float(np.mean(pred[y == c] == c)) for c in np.unique(y)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("prefix", help="data/act_<日時>_<名前> (末尾の _eeg.csv は付けない)")
    ap.add_argument("--out", default="", help="書き出し先 (既定: logs/<データ名>)")
    ap.add_argument("--no-plot", action="store_true")
    a = ap.parse_args()
    t, x, gyro, ev = D.load(a.prefix)
    fs, eeg, emg, eog = D.preprocess(t, x)
    X, y, g, waves, skipped = trials(t, fs, eeg, emg, eog, gyro, ev)
    out = Path(a.out) if a.out else ROOT / "logs" / Path(a.prefix).name
    out.mkdir(parents=True, exist_ok=True)
    lines = []

    def w(s=""):
        print(s, flush=True); lines.append(s)

    person = next((e.get("person") for e in ev if e["type"] == "person"), "?")
    order = next((e["names"] for e in ev if e["type"] == "actions"), sorted(np.unique(y)))
    acts = [c for c in order if c in set(y)]
    w("データ: %s  (着けていた人 %s, fs %.1f Hz, 試行 %d, ブロック %d)" % (a.prefix, person, fs, len(y), len(np.unique(g))))
    w("※ 額の動作は眼電・筋電で、脳波ではない。「目を閉じる」の α だけが脳波。")
    snd = next((e for e in ev if e["type"] == "sound_ok"), None)
    checks = [e for e in ev if e["type"] == "muse_check"]
    shaky = sum(1 for e in ev if e["type"] == "cue" and e.get("q") and 1 in e["q"])
    w("音の確認: %s" % ("聞こえた (出力先 %s)" % snd.get("output", "?") if snd else "記録なし (この確認が入る前の録音)"))
    if checks:
        w("Muse の確認 (始め・休憩ごと): " + "  ".join("%s %s" % (e["where"], "".join(MARK[c] for c in (e["q"] or [])))
                                               for e in checks))
    w("使わなかった試行: 額の電極が ✕ %d / データの欠け %d　　直前に △ があった試行: %d" % (
        skipped["✕"], skipped["欠け"], shaky))
    w()
    mov = X[:, MOV].max(axis=1) > 15
    w("試行数 (頭が動いた試行):  " + "  ".join("%s %d(%d)" % (c, (y == c).sum(), (mov & (y == c)).sum()) for c in acts))
    w()

    fe = SETS["額 (AF7/AF8)"]
    # 1. 各動作 vs 休み
    w("■ 1. 各動作 と 休み を見分けられるか (額のみ、正解率はクラスごとの平均、でたらめなら 50%)")
    w("   いちばん効いている特徴 (休みとの差 / 休みのばらつき)")
    vs_rest = {}
    if REST in acts:
        r = X[y == REST]
        for c in acts:
            if c == REST:
                continue
            m = np.isin(y, [c, REST])
            pred = predict(X[m][:, fe], y[m], g[m])
            if pred is None:
                w("   %-8s 試行が少なすぎる" % c); continue
            acc = float(np.mean(list(recalls(y[m], pred).values())))
            vs_rest[c] = acc
            xc = X[y == c][:, fe]
            d = (xc.mean(0) - r[:, fe].mean(0)) / (r[:, fe].std(0) + 1e-9)
            top = np.argsort(-np.abs(d))[:2]
            w("   %-8s %5.1f%%   %s" % (c, 100 * acc, ", ".join("%s %+.1f" % (FEAT_NAMES[k], d[k]) for k in top)))
    else:
        w("   (休み を録っていないので飛ばす)")
    w()

    # 2. 全部まとめて
    w("■ 2. 全部の動作をまとめて当てる (でたらめなら %.1f%%)" % (100 / len(acts)))
    conf_best = None
    for sname, sl in SETS.items():
        pred = predict(X[:, sl], y, g)
        if pred is None:
            w("   %-12s 試行が少なすぎる" % sname); continue
        rc = recalls(y, pred)
        w("   %-12s %5.1f%%" % (sname, 100 * np.mean(list(rc.values()))))
        if sname.startswith("額"):
            conf_best = (pred, rc)
    if conf_best:
        pred, rc = conf_best
        w("   額のみ、動作ごとの正解率:  " + "  ".join("%s %.0f%%" % (c, 100 * rc[c]) for c in acts))
        pairs = []
        for c1, c2 in itertools.permutations(acts, 2):
            n = int(np.sum((y == c1) & (pred == c2)))
            if n:
                pairs.append((n / max(1, (y == c1).sum()), c1, c2, n))
        pairs.sort(reverse=True)
        if pairs:
            w("   取り違えやすい (本当 → 当てた):  " + "  ".join("%s→%s %d回" % (c1, c2, n) for _, c1, c2, n in pairs[:8]))
    w()

    # 3. 見分けやすい組み合わせ (欲張りに 1 つずつ足す)
    w("■ 3. 見分けやすい組み合わせ (額のみ。休み から始めて、いちばん苦手な動作の正解率が高く保てるものを足していく)")
    chosen = [REST] if REST in acts else [max(vs_rest, key=vs_rest.get)] if vs_rest else acts[:1]
    rest_pool = [c for c in acts if c not in chosen]
    while rest_pool:
        best = None
        for c in rest_pool:
            m = np.isin(y, chosen + [c])
            pred = predict(X[m][:, fe], y[m], g[m])
            if pred is None:
                continue
            rc = recalls(y[m], pred)
            key = (min(rc.values()), np.mean(list(rc.values())))
            if best is None or key > best[0]:
                best = (key, c)
        if best is None:
            break
        (worst, mean), c = best
        chosen.append(c); rest_pool.remove(c)
        w("   %2d 個  平均 %5.1f%%  いちばん苦手 %5.1f%%   %s" % (len(chosen), 100 * mean, 100 * worst, " / ".join(chosen)))
    w()
    w("目安: 操作に使うなら「いちばん苦手」が 90% 以上の組み合わせまで。")
    (out / "analysis.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out / "features.json").write_text(json.dumps({"names": FEAT_NAMES, "vs_rest": vs_rest}, ensure_ascii=False, indent=1),
                                       encoding="utf-8")
    if not a.no_plot and waves:
        plot(waves, acts, fs, out / "waveforms.png")
    print("書き出し:", out)
    return 0


def plot(waves, acts, fs, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    have = {f.name for f in font_manager.fontManager.ttflist}
    for name in ("Yu Gothic", "Meiryo", "MS Gothic", "Hiragino Sans", "Noto Sans CJK JP"):
        if name in have:
            plt.rcParams["font.family"] = name; break
    n = len(acts); cols = 4; rows = -(-n // cols)
    fig, axs = plt.subplots(rows, cols, figsize=(4.2 * cols, 3.0 * rows), sharex=True, squeeze=False)
    tt = np.arange(int(fs * 3.5)) / fs + PRE[0]
    lim = max(50.0, float(np.percentile(np.abs(np.concatenate([w[1] for w in waves])), 99)))
    for ax, c in zip(axs.flat, acts):
        e = np.array([w[1] for w in waves if w[0] == c]); m = np.array([w[2] for w in waves if w[0] == c])
        for k, col, lab in ((0, "#2563eb", "AF7 (左の額)"), (1, "#dc2626", "AF8 (右の額)")):
            mu = e[:, :, k].mean(0); se = e[:, :, k].std(0) / np.sqrt(len(e))
            ax.plot(tt, mu, color=col, lw=1.6, label=lab); ax.fill_between(tt, mu - se, mu + se, color=col, alpha=0.18)
        ax2 = ax.twinx()
        ax2.plot(tt, m.mean(0).mean(1), color="#16a34a", lw=1.0, alpha=0.8)
        ax2.set_yticks([])
        ax.axvline(0, color="#888", lw=0.8, ls="--")
        ax.set_ylim(-lim, lim); ax.set_title("%s  (%d 回)" % (c, len(e)), fontsize=11)
        ax.grid(alpha=0.25)
    for ax in list(axs.flat)[n:]:
        ax.axis("off")
    axs[0, 0].legend(fontsize=8, loc="upper left")
    fig.supxlabel("合図からの秒   (青・赤 = 眼電 µV、緑 = 額の筋電の強さ、帯 = 平均の誤差)")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    raise SystemExit(main())
