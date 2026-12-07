"""電極の接触をリアルタイムで見るメーター (1 秒ごとに 1 行)。

Terminal.app で開いてオーナーに見てもらう。指で電極を押さえたときに
「✕ 浮いている」が「○」に変われば付け方の問題、変わらなければ電極側の問題。

  python tools/contact_meter.py --seconds 45 --cues "0:右耳を押さえて,15:左のおでこを押さえて,30:離して"
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from scipy import signal

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from eegstate.sources import LSLSource  # noqa: E402

NAMES = ["TP9 左耳", "AF7 左額", "AF8 右額", "TP10 右耳"]


MARKS = ["○", "△", "✕"]


def contact_state(raw: np.ndarray, filt: np.ndarray, fs: float, robust: bool = False) -> tuple:
    """(0 ○良 / 1 △不安定 / 2 ✕浮いている, 揺れ µV)。
    robust=True は揺れを 0.25 秒ごとの揺れの中央値で見る (休憩中のまばたき 1 回で △ にしない)。"""
    rail = float(np.mean(np.abs(raw) > 900))
    f, p = signal.welch(raw - raw.mean(), fs=fs, nperseg=min(256, len(raw)))
    tot = p[(f >= 1) & (f <= 100)].sum() + 1e-12
    hum = p[(f >= 48) & (f <= 52)].sum() / tot
    k = int(fs * 0.25)
    if robust and len(filt) >= 2 * k:
        sd = float(np.median([filt[i:i + k].std() for i in range(0, len(filt) - k + 1, k)]))
    else:
        sd = float(filt.std())
    if rail > 0.05 or (hum > 0.5 and raw.std() > 200):
        return 2, sd
    if sd > 60:
        return 1, sd
    return 0, sd


def label(raw: np.ndarray, filt: np.ndarray, fs: float) -> str:
    code, sd = contact_state(raw, filt, fs)
    return ["○         %4.0f", "△不安定   %4.0f", "✕浮いている %4.0f"][code] % sd


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=45)
    ap.add_argument("--cues", default="", help='"秒:読み上げ文,..."')
    a = ap.parse_args()
    cues = []
    for part in a.cues.split(","):
        if ":" in part:
            t, txt = part.split(":", 1)
            cues.append((float(t), txt.strip()))

    src = LSLSource(timeout=10)
    src.start()
    fs = src.fs
    notch = signal.tf2sos(*signal.iirnotch(50.0, 30.0, fs=fs))
    band = signal.butter(2, (1.0, 45.0), btype="bandpass", fs=fs, output="sos")
    buf = np.zeros((0, 4))
    t0 = time.time()
    fired = set()
    last = 0
    print("秒   " + "  ".join("%-16s" % n for n in NAMES) + "  (数字はフィルタ後の揺れ µV, 60 以下が良)", flush=True)
    while time.time() - t0 < a.seconds:
        el = time.time() - t0
        for i, (ct, txt) in enumerate(cues):
            if i not in fired and el >= ct:
                fired.add(i)
                print(">>> %s" % txt, flush=True)
                if sys.platform == "win32":
                    from win_compat import say as _say
                    _say(txt)
                else:
                    subprocess.Popen(["say", "-v", "Kyoko", txt])
        c = src.read()
        if c is not None:
            buf = np.vstack([buf, c[0]])[-int(fs * 4):]
        if int(el) > last and buf.shape[0] >= fs * 2:
            last = int(el)
            w = buf[-int(fs * 2):]
            filt = signal.sosfiltfilt(band, signal.sosfiltfilt(notch, w, axis=0), axis=0)
            seg = slice(-int(fs), None)
            print("%3ds  " % last + "  ".join("%-16s" % label(w[seg, i], filt[seg, i], fs) for i in range(4)), flush=True)
        time.sleep(0.01)
    src.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
