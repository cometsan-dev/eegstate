"""電極が「赤」になる原因を、録音から切り分ける (接触不良か、目・筋肉の本物の信号か)。

  python tools/contact_diag.py data/play_20261125_1550_yuki

Muse 2016 は muselsl 経由では電極の抵抗 (本当の接触) を送らない。neuro_core の「緑/黄/赤」は信号の暴れ具合
(2 秒の 1〜45 Hz の標準偏差 60 / 150 µV、振り切れ) で決めているので、本物の大きな信号でも赤になりうる。
ここでは 2 秒ごとに次を測り、電極どうし・赤の窓と緑の窓で比べる:

  50Hz   : 電源ノイズ (49〜51 Hz) の強さ。接触が悪い (抵抗が高い) と大きくなる
  跳び   : 隣のサンプルとの差の中央値。接触が浮く・こすれると、ありえない急な跳びが出る
  漂い   : 1 Hz 未満のゆっくりした変化。接触が悪いと大きい
  目     : 1〜4 Hz。目の動き・まばたきが大きい。AF7 と AF8 で一緒に動くはず (相関: + まばたき / − 左右の視線)
  筋     : 20〜45 Hz。噛みしめ・眉・額の筋肉。ほかの電極と一緒に上がるはず
結果は logs/contactdiag_<日時>_<名前>/result.txt
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
from scipy import signal

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
import lag_scan as ls  # noqa: E402
import neuro_core as nc  # noqa: E402

FS = 256.0


def bp(x, lo, hi):
    if lo <= 0:
        sos = signal.butter(4, hi, btype="lowpass", fs=FS, output="sos")
    else:
        sos = signal.butter(4, (lo, hi), btype="bandpass", fs=FS, output="sos")
    return signal.sosfiltfilt(sos, x, axis=0)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("prefix")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    t, x, _, _ = ls.load(a.prefix)
    name = Path(a.prefix).name
    person = name.rsplit("_", 1)[-1]
    out = Path(a.out) if a.out else ROOT / "logs" / ("contactdiag_%s_%s" % (time.strftime("%Y%m%d_%H%M"), person))
    out.mkdir(parents=True, exist_ok=True)
    xc = x - np.median(x, axis=0)
    notch = signal.sosfiltfilt(signal.tf2sos(*signal.iirnotch(50.0, 30.0, fs=FS)), xc, axis=0)
    f145 = bp(notch, 1, 45)
    eye = bp(notch, 1, 4)
    mus = bp(notch, 20, 45)
    drift = bp(xc, 0, 1)
    line = bp(xc, 49, 51)
    n = int(2 * FS)
    rows = []
    for s in range(0, len(x) - n, n):
        e = s + n
        lv = nc.contact_level(x[s:e], f145[s:e])
        rows.append(dict(
            level=lv, sd=f145[s:e].std(axis=0), line=line[s:e].std(axis=0), jump=np.median(np.abs(np.diff(x[s:e], axis=0)), axis=0),
            drift=drift[s:e].std(axis=0), eye=eye[s:e].std(axis=0), mus=mus[s:e].std(axis=0),
            rail=np.mean(np.abs(x[s:e]) > nc.RAIL_UV, axis=0),
            c_eye=np.corrcoef(eye[s:e, 1], eye[s:e, 2])[0, 1],
            c_mus=np.corrcoef(mus[s:e, 1], mus[s:e, 2])[0, 1]))
    L = np.array([r["level"] for r in rows])
    lines = []

    def w(s=""):
        print(s, flush=True); lines.append(s)

    w("%s  %.1f 分 (2 秒の窓 %d 個)" % (name, len(x) / FS / 60, len(rows)))
    w("")
    w("色の割合 (緑 / 黄 / 赤)")
    for j, c in enumerate(nc.CH):
        w("  %-5s %3.0f%% / %3.0f%% / %3.0f%%" % (c, *(100 * np.mean(L[:, j] == k) for k in (0, 1, 2))))
    w("")
    w("電極ごとの中央値 (µV)。カッコ内は AF7 が赤の窓だけ")
    red = L[:, 1] == 2
    keys = [("sd", "ばらつき 1-45Hz"), ("line", "50Hz 電源"), ("jump", "跳び"), ("drift", "漂い <1Hz"),
            ("eye", "目 1-4Hz"), ("mus", "筋 20-45Hz"), ("rail", "振り切れ割合")]
    w("  %-16s " % "" + "".join("%-18s" % c for c in nc.CH))
    for k, lab in keys:
        v = np.array([r[k] for r in rows])
        cells = []
        for j in range(4):
            al = np.median(v[:, j]); rd = np.median(v[red, j]) if red.any() else np.nan
            cells.append(("%.2f (%.2f)" if k == "rail" else "%.1f (%.1f)") % (al, rd))
        w("  %-16s " % lab + "".join("%-18s" % c for c in cells))
    ce = np.array([r["c_eye"] for r in rows]); cm = np.array([r["c_mus"] for r in rows])
    w("")
    w("AF7 と AF8 の一緒に動く度合い (相関、中央値): 目 1-4Hz %.2f (AF7 赤の窓 %.2f) / 筋 20-45Hz %.2f (赤 %.2f)" % (
        np.nanmedian(ce), np.nanmedian(ce[red]) if red.any() else np.nan, np.nanmedian(cm), np.nanmedian(cm[red]) if red.any() else np.nan))
    # 見立て
    v = {k: np.array([r[k] for r in rows]) for k, _ in keys}
    af7, af8 = 1, 2
    w("")
    w("見立て (AF7 を AF8 と比べて):")
    def ratio(k, mask=None):
        m = np.ones(len(rows), bool) if mask is None else mask
        return np.median(v[k][m, af7]) / max(1e-6, np.median(v[k][m, af8]))
    for k, lab in keys[:6]:
        w("  %-14s AF7 は AF8 の %.1f 倍 (AF7 赤の窓で %.1f 倍)" % (lab, ratio(k), ratio(k, red) if red.any() else np.nan))
    hints = []
    if ratio("line", red if red.any() else None) > 3:
        hints.append("50 Hz の電源ノイズが AF7 だけ大きい → 電極と肌の間の抵抗が高い (接触不良) のしるし")
    if ratio("jump", red if red.any() else None) > 3:
        hints.append("急な跳びが AF7 だけ大きい → 電極が浮く・こすれる (接触不良) のしるし")
    if ratio("drift", red if red.any() else None) > 3:
        hints.append("ゆっくりした漂いが AF7 だけ大きい → 接触が不安定のしるし")
    if red.any() and np.nanmedian(np.abs(ce[red])) < 0.3:
        hints.append("AF7 が赤の時、目の帯域が AF8 とほとんど一緒に動かない → 目の動きなら両方に出るので、目が原因とは考えにくい")
    if red.any() and np.nanmedian(np.abs(ce[red])) >= 0.5:
        hints.append("AF7 が赤の時、目の帯域が AF8 と一緒に動いている → 目の動き・まばたきの可能性")
    if ratio("mus", red if red.any() else None) > 3 and (not red.any() or np.nanmedian(cm[red]) < 0.3):
        hints.append("20〜45 Hz が AF7 だけ大きく、AF8 と一緒に動かない → 額の片側の筋肉か、接触不良の雑音")
    for h in hints or ["はっきりした手がかりなし"]:
        w("  - " + h)
    (out / "result.txt").write_text("\n".join(lines), encoding="utf-8")
    print("→", out / "result.txt")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
