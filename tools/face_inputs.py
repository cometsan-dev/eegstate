"""額の眼電から 視線 左/右・左ウインク/右ウインク を、ジャイロから 首振り 左/右 を、リアルタイムで取り出す部品。
tools/live_check.py (確認画面) から使う。マイクラ操作にもそのまま使える形にしてある。

決まり (2026-12-06 ワイ君の録音 act_20261206_1446_wai / act_20261206_1532_wai から決めた。別の日の確認はまだ):
  額のどちらかが WINK_UV を超えたら、0.6 秒集めて
    左の額 (AF7) の山が WINK_UV 超え かつ 右の 2 倍以上   → 左ウインク
    右の額 (AF8) の山が WINK_UV 超え かつ 左の 2 倍以上   → 右ウインク
    両方大きい                                              → 両目のまばたき (ここでは出さない。mc_inputs.py が数える)
  左右の差 (AF8 − AF7) が GAZE_UV を超えたら、最初に振れた向きで
    − → 視線 左、+ → 視線 右。視線のあと 2 秒以内の逆向きの振れは「戻り」として数えない
  ジャイロの左右の速さが FLICK_DPS を超えたら 首振り 左/右。1 秒以内の逆向きは「戻り」として数えない
どれも眼電・頭の動きで、脳波ではない。
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import List, Optional

import numpy as np
from scipy import signal

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from eegstate.processing import OnlineSOS  # noqa: E402

WINK_UV = 150.0
GAZE_UV = 35.0
COLLECT_S = 0.6
GAZE_RETURN_S = 2.0
WINK_HOLDOFF_S = 1.0     # ウインク・強いまばたきのあと、この秒数は視線を数えない
FLICK_DPS = 60.0
HEAD_RETURN_S = 1.0

NAMES = {"gaze_L": "視線 左", "gaze_R": "視線 右", "wink_L": "左ウインク", "wink_R": "右ウインク",
         "head_L": "首振り 左", "head_R": "首振り 右", "jaw_down": "噛みしめ", "double_blink": "2回まばたき",
         "blink": "まばたき"}


class FaceDetector:
    """push(x, t, blocked) に Muse の 4ch (TP9, AF7, AF8, TP10) を渡すと、[(種類, 値)] を返す。
    種類: "gaze_L" / "gaze_R" / "wink_L" / "wink_R"。blocked (噛みしめ中・頭を振っている間) は始めない。"""

    def __init__(self, fs: float, notch: float = 50.0):
        self.fs = fs
        b, a = signal.iirnotch(notch, 30.0, fs=fs)
        self.f_notch = OnlineSOS(signal.tf2sos(b, a), 2)
        self.f_hp = OnlineSOS(signal.butter(2, 0.3, btype="highpass", fs=fs, output="sos"), 2)
        self.f_lp = OnlineSOS(signal.butter(2, 6.0, btype="lowpass", fs=fs, output="sos"), 2)
        self.state: Optional[dict] = None
        self.quiet_until = 0.0
        self.last_gaze = (-1e9, 0)          # (時刻, 向き -1/+1)
        self.no_gaze_until = 0.0            # ウインクの直後は視線を数えない (閉じて開けたあとの尾を視線と取り違える)
        self.t_start: Optional[float] = None
        self.last = np.zeros(3)             # 直近の (AF7, AF8, 右−左)。画面の波形用

    def push(self, x: np.ndarray, t: np.ndarray, blocked: bool = False) -> List[tuple]:
        ev: List[tuple] = []
        f = self.f_lp(self.f_hp(self.f_notch(x[:, [1, 2]])))
        if self.t_start is None:
            self.t_start = float(t[0])
        settle = float(t[0]) - self.t_start < 3.0           # フィルタが落ち着くまで (3 秒) は数えない
        for (a7, a8), tt in zip(f, t):
            h = a8 - a7
            s = self.state
            if s is None:
                if settle or blocked or tt < self.quiet_until:
                    continue
                if abs(h) > GAZE_UV or a7 > WINK_UV or a8 > WINK_UV:
                    self.state = {"t0": tt, "m7": a7, "m8": a8, "hf": h, "hf_done": False, "blocked": False}
                continue
            s["blocked"] |= blocked
            s["m7"] = max(s["m7"], a7); s["m8"] = max(s["m8"], a8)
            if not s["hf_done"]:
                if tt - s["t0"] <= 0.4 and abs(h) >= abs(s["hf"]) and np.sign(h) == np.sign(s["hf"]):
                    s["hf"] = h
                elif np.sign(h) != np.sign(s["hf"]) or tt - s["t0"] > 0.4:
                    s["hf_done"] = True
            if tt - s["t0"] < COLLECT_S:
                continue
            self.state = None
            self.quiet_until = tt + 0.3
            if s["blocked"]:
                continue
            m7, m8, hf = s["m7"], s["m8"], s["hf"]
            info = {"af7": round(float(m7)), "af8": round(float(m8)), "rl": round(float(hf))}
            if m7 > WINK_UV and m7 > 2 * m8:
                ev.append(("wink_L", info)); self.no_gaze_until = tt + WINK_HOLDOFF_S
            elif m8 > WINK_UV and m8 > 2 * m7:
                ev.append(("wink_R", info)); self.no_gaze_until = tt + WINK_HOLDOFF_S
            elif max(m7, m8) >= WINK_UV:
                self.no_gaze_until = tt + WINK_HOLDOFF_S
                continue                                   # 両目 = まばたき (mc_inputs.py が数える)
            elif abs(hf) > GAZE_UV and tt >= self.no_gaze_until:
                d = 1 if hf > 0 else -1
                lt, ld = self.last_gaze
                if tt - lt < GAZE_RETURN_S and d == -ld:
                    self.last_gaze = (-1e9, 0)             # 戻りの振れ
                    continue
                self.last_gaze = (tt, d)
                ev.append(("gaze_R" if d > 0 else "gaze_L", info))
        if len(f):
            self.last = np.array([f[-1, 0], f[-1, 1], f[-1, 1] - f[-1, 0]])
        self.trace = f
        return ev


class HeadFlick:
    """ジャイロの左右の速さ (度/秒、右が +) から 首振り 左/右 を出す。最初の 2 秒 (頭を止める) でずれを測る。"""

    def __init__(self, yaw_axis: int = 2, flip: bool = False, lo: float = 20.0):
        self.axis, self.flip, self.lo = yaw_axis, flip, lo
        self.bias: Optional[np.ndarray] = None
        self._calib: list = []
        self.rate = 0.0
        self.above = 0
        self.last = (-1e9, 0)
        self.t_last = -1e9

    @property
    def ready(self) -> bool:
        return self.bias is not None

    def push(self, g: np.ndarray, now: float, dt: float) -> List[tuple]:
        ev: List[tuple] = []
        if g is None or not len(g):
            return ev
        if self.bias is None:
            self._calib += list(g)
            if len(self._calib) >= 104:                    # 52 Hz × 2 秒
                arr = np.array(self._calib)
                if np.any(arr.std(axis=0) > 4.0):
                    self._calib = []                       # 動いた → 測り直す
                else:
                    self.bias = np.median(arr, axis=0)
            return ev
        for row in g:
            w = row - self.bias
            if np.all(np.abs(w) < self.lo * 0.4):
                self.bias += (row - self.bias) * 0.002     # 静かなときだけ、ずれをゆっくり追う
            r = float(w[self.axis]) * (-1 if self.flip else 1)
            self.rate = r
            d = 1 if r > FLICK_DPS else (-1 if r < -FLICK_DPS else 0)
            if d and d != self.above:
                lt, ld = self.last
                if not (now - lt < HEAD_RETURN_S and d == -ld) and now - self.t_last > 0.4:
                    ev.append(("head_R" if d > 0 else "head_L", {"dps": round(r)}))
                    self.last = (now, d); self.t_last = now
                elif now - lt < HEAD_RETURN_S and d == -ld:
                    self.last = (-1e9, 0)                  # 戻りの振れ
            self.above = d
        return ev

    @property
    def moving(self) -> bool:
        return abs(self.rate) > self.lo
