"""実験用ビューア: Muse から取れる「まばたき・噛みしめ・眠気 以外」の要素を全部並べる。

eegstate 本体の検出ロジックとは独立 (LSL を読むだけ)。どれも実験的で、
実体は脳波より 眼電 (EOG)・筋電 (EMG)・頭の動き (加速度/ジャイロ) が中心。

  頭の動き  : うなずき / 首振り / 首かしげ (ジャイロ), 傾き角 (加速度)
  噛みしめ  : 左 / 右 / 両側 (TP9 と TP10 の筋電の比)
  眉上げ    : 額 (AF7/AF8) の筋電が耳より強い
  まばたき  : 両目 / 左ウインク / 右ウインク (AF7 と AF8 の眼電の比)
  視線      : 左 / 右 (AF8−AF7 の眼電。g キーで較正)
  目閉じ    : 耳 2ch の α 比
  α ピーク  : 耳 2ch の 7〜13 Hz の山の周波数
  感情 (参考): 額の左右 α 差。根拠が弱いので参考値

  python tools/extras_view.py                       # Muse (muselsl stream --acc --gyro が必要)
  python tools/extras_view.py --lsl-name FakeMuse   # tools/fake_muse_lsl.py で試験

キー: r ベースライン取り直し (最初の 15 秒は目を開けて静止)
      g 視線の較正 (声の指示)   h 頭の動きの較正 (声の指示)   f 全画面   q 終了
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from collections import deque
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pyqtgraph as pg
from PyQt6 import QtCore, QtWidgets
from scipy import signal

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from eegstate.processing import OnlineSOS  # noqa: E402

CH = ["TP9", "AF7", "AF8", "TP10"]
CH_COLORS = ["#60a5fa", "#f472b6", "#fb923c", "#34d399"]
AX_COLORS = ["#f87171", "#4ade80", "#60a5fa"]
BASELINE_S = 15.0
HIST_S = 10.0

TILES = [  # (key, 表示名, 色)
    ("nod", "うなずき", "#22c55e"), ("shake", "首振り", "#ef4444"), ("roll", "首かしげ", "#eab308"),
    ("jaw_L", "噛みしめ 左", "#f97316"), ("jaw_R", "噛みしめ 右", "#f97316"), ("jaw_B", "噛みしめ 両側", "#f97316"),
    ("brow", "眉上げ", "#ec4899"), ("blink", "まばたき", "#38bdf8"), ("eyes", "目閉じ", "#8b5cf6"),
    ("wink_L", "左ウインク", "#06b6d4"), ("wink_R", "右ウインク", "#06b6d4"), ("tilt", "傾き —", "#a3a3a3"),
    ("gaze_L", "視線 左", "#14b8a6"), ("gaze_R", "視線 右", "#14b8a6"), ("still", "静止", "#64748b"),
]
FLASH_S = 1.0
MUTE = False


def say(text: str) -> None:
    if MUTE:
        return
    if sys.platform == "win32":            # Windows の日本語音声 (tools/win_compat.py)。Mac は下の say のまま
        from win_compat import say as _say
        _say(text)
        return
    try:
        subprocess.Popen(["say", "-v", "Kyoko", text])
    except Exception:
        pass


class Inlets:
    def __init__(self, name: str, timeout: float = 15.0):
        import pylsl
        self.pylsl = pylsl
        self.eeg = self._open(name, "EEG", timeout, required=True)
        self.acc = self._open(name, "ACC", 3.0)
        self.gyro = self._open(name, "GYRO", 3.0)
        info = self.eeg.info()
        self.fs = float(info.nominal_srate()) or 256.0
        labels = []
        ch = info.desc().child("channels").child("channel")
        for _ in range(info.channel_count()):
            labels.append(ch.child_value("label").strip().upper().replace(" ", "")); ch = ch.next_sibling()
        self.idx = [labels.index(c) for c in CH] if all(c in labels for c in CH) else [0, 1, 2, 3]

    def _open(self, name, typ, timeout, required=False):
        if sys.platform == "win32":        # muselsl と BlueMuse の両方を探す (tools/win_compat.py)
            from win_compat import resolve_stream
            s = resolve_stream(name, typ, timeout)
        else:
            s = self.pylsl.resolve_bypred("name='%s' and type='%s'" % (name, typ), 1, timeout)
        if not s:
            if required:
                raise RuntimeError("LSL の %s ストリーム (name=%s) が見つかりません" % (typ, name))
            return None
        return self.pylsl.StreamInlet(s[0], max_chunklen=12)

    def pull(self, inlet):
        if inlet is None:
            return None
        d, ts = inlet.pull_chunk(timeout=0.0, max_samples=4096)
        if not d:
            return None
        return np.asarray(d, dtype=float), np.asarray(ts, dtype=float)


class Ring:
    def __init__(self, n: int, ch: int):
        self.x = np.zeros((n, ch)); self.t = np.zeros(n); self.n = 0; self.cap = n

    def add(self, x: np.ndarray, t: np.ndarray) -> None:
        k = x.shape[0]
        if k >= self.cap:
            self.x[:] = x[-self.cap:]; self.t[:] = t[-self.cap:]; self.n = self.cap; return
        self.x = np.roll(self.x, -k, axis=0); self.t = np.roll(self.t, -k)
        self.x[-k:] = x; self.t[-k:] = t; self.n = min(self.cap, self.n + k)

    def last(self, k: int):
        k = min(k, self.n)
        return self.x[self.cap - k:], self.t[self.cap - k:]


class Extras:
    """特徴量と検出。tick() を 10 Hz で呼ぶ。"""

    def __init__(self, fs: float, on_event, notch: float = 50.0):
        self.fs = fs
        self.on_event = on_event
        b, a = signal.iirnotch(notch, 30.0, fs=fs)
        self.f_notch = OnlineSOS(signal.tf2sos(b, a), 4)
        self.f_hp = OnlineSOS(signal.butter(2, 0.3, btype="highpass", fs=fs, output="sos"), 4)
        self.f_emg = OnlineSOS(signal.butter(4, (20.0, 45.0), btype="bandpass", fs=fs, output="sos"), 4)
        self.f_eog = OnlineSOS(signal.butter(2, 8.0, btype="lowpass", fs=fs, output="sos"), 2)
        self.f_heog = OnlineSOS(signal.butter(2, 3.0, btype="lowpass", fs=fs, output="sos"), 1)
        self.sos_q = signal.butter(2, (1.0, 45.0), btype="bandpass", fs=fs, output="sos")
        n = int(fs * 12)
        self.clean = Ring(n, 4); self.raw = Ring(int(fs * 2), 4)
        self.emg_sq = Ring(int(fs * 1), 4)
        self.eog = Ring(n, 2); self.heog = Ring(n, 1)
        self.acc = Ring(52 * 12, 3); self.gyro = Ring(52 * 12, 3)
        self.reset_baseline()
        # 表示用の履歴 (10 Hz)
        self.hist: Dict[str, deque] = {k: deque(maxlen=int(HIST_S * 10) + 5) for k in
                                       ["t", "emg0", "emg1", "emg2", "emg3", "alpha", "asym", "arousal", "heog", "pitch", "roll"]}
        self.state: Dict[str, float] = {}
        self.flash: Dict[str, float] = {}
        self.quality = [2, 2, 2, 2]
        self.iaf = float("nan")
        self.eyes_closed = False
        self._ec_since: Optional[float] = None
        self._open_since: Optional[float] = None
        self.gaze_sign: Optional[float] = None   # 較正で決まる: 左を見たときの急な変化の符号の逆
        self.gaze_thr = 40.0                      # サッカード (急な視線移動) とみなす変化量 µV
        self.gaze_pos = 0                         # -1 左 / 0 正面 / +1 右
        self._gaze_t = -1e9
        self.last_step = 0.0
        self.axis_map = {1: "nod", 2: "shake", 0: "roll"}   # 既定: y=うなずき, z=首振り, x=首かしげ
        self._last_evt: Dict[str, float] = {}
        self._blink = {"above": False}
        self.now = 0.0

    # ------------------------------------------------------------------
    def reset_baseline(self) -> None:
        self.t_base0: Optional[float] = None
        self.base_ready = False
        self._b: Dict[str, List] = {"emg": [], "eog": [], "alpha": [], "asym": [], "arousal": [], "gyro": [], "acc": []}
        self.base: Dict[str, object] = {}

    def baseline_progress(self) -> float:
        if self.base_ready:
            return 1.0
        if self.t_base0 is None:
            return 0.0
        return min(1.0, (self.now - self.t_base0) / BASELINE_S)

    # ------------------------------------------------------------------
    def push_eeg(self, x: np.ndarray, t: np.ndarray) -> None:
        self.raw.add(x, t)
        xn = self.f_notch(x)
        xh = self.f_hp(xn)
        self.clean.add(xh, t)
        e = self.f_emg(xh)
        self.emg_sq.add(e ** 2, t)
        f = self.f_eog(xh[:, [1, 2]])
        self.eog.add(f, t)
        h = self.f_heog(xn[:, 2:3] - xn[:, 1:2])   # 視線はハイパスを通さない (見続けても値が戻らないように)
        self.heog.add(h, t)
        self.now = float(t[-1])
        if self.t_base0 is None:
            self.t_base0 = self.now
        self._scan_blinks(f, t)

    def push_acc(self, x, t) -> None:
        self.acc.add(x, t)

    def push_gyro(self, x, t) -> None:
        self.gyro.add(x, t)

    # ------------------------------------------------------------------
    def _event(self, key: str, refractory: float = 1.0, **vals) -> None:
        if self.now - self._last_evt.get(key, -1e9) < refractory:
            return
        self._last_evt[key] = self.now
        self.flash[key] = self.now
        self.on_event(key, vals)

    def _scan_blinks(self, f: np.ndarray, t: np.ndarray) -> None:
        if not self.base_ready:
            return
        b = self._blink
        thr = self.base["blink_thr"]
        af7_ok = self.quality[1] == 0          # 左額は「良」のときだけ使う (可でもノイズで偽ウインクが出る)
        jaw_or_brow = self.state.get("emg_active", 0) > 0
        for (a7, a8), tt in zip(f, t):
            m = max(abs(a7) if af7_ok else 0.0, abs(a8))
            if not b["above"]:
                if m > thr:
                    b.update(above=True, t0=tt, p7=abs(a7), p8=abs(a8), s7=a7, s8=a8, pm=m)
            else:
                if abs(a7) > b["p7"]:
                    b["p7"], b["s7"] = abs(a7), a7
                if abs(a8) > b["p8"]:
                    b["p8"], b["s8"] = abs(a8), a8
                b["pm"] = max(b["pm"], m)
                if m < 0.7 * thr:
                    b["above"] = False
                    dur = tt - b["t0"]
                    if not (0.05 <= dur <= 0.8) or jaw_or_brow:
                        continue
                    p7, p8 = b["p7"], b["p8"]
                    # 左右が逆向きに振れた = 視線の左右移動 (まばたきではない)
                    if af7_ok and b["s7"] * b["s8"] < 0 and min(p7, p8) > 0.3 * thr:
                        continue
                    # ハイパスの戻り (直前の山の逆符号で小さい) は数えない
                    sign = np.sign(b["s8"] if p8 >= p7 or not af7_ok else b["s7"])
                    lb = getattr(self, "_last_blink", None)
                    if lb and tt - lb[0] < 0.6 and sign != lb[1] and b["pm"] < 0.8 * lb[2]:
                        continue
                    self._last_blink = (tt, sign, b["pm"])
                    if af7_ok and p7 > 2.5 * p8:
                        self._event("wink_L", 0.4, af7=round(p7), af8=round(p8))
                    elif af7_ok and p8 > 2.5 * p7:
                        self._event("wink_R", 0.4, af7=round(p7), af8=round(p8))
                    else:
                        self._event("blink", 0.25, af7=round(p7), af8=round(p8))

    def _quality(self) -> None:
        w, _ = self.clean.last(int(self.fs))
        r, _ = self.raw.last(int(self.fs))
        if w.shape[0] < self.fs // 2:
            return
        y = signal.sosfiltfilt(self.sos_q, w, axis=0)
        for i in range(4):
            sd = float(y[:, i].std()); rail = float(np.mean(np.abs(r[:, i]) > 900))
            self.quality[i] = 2 if (rail > 0.05 or sd > 150) else (1 if sd > 60 else 0)

    def _psd(self, seconds: float = 2.0):
        w, _ = self.clean.last(int(self.fs * seconds))
        if w.shape[0] < int(self.fs * seconds):
            return None, None
        f, p = signal.welch(w, fs=self.fs, nperseg=w.shape[0], axis=0, window="hann")
        return f, p

    # ------------------------------------------------------------------
    def tick(self) -> None:
        if self.clean.n < self.fs * 2:
            return
        now = self.now
        self._quality()
        # --- 筋電 RMS (直近 0.25 s) ---
        e, _ = self.emg_sq.last(int(self.fs * 0.25))
        rms = np.sqrt(e.mean(axis=0))
        # --- α 比 (耳) / 額の左右差 / α ピーク ---
        f, p = self._psd()
        alpha = asym = arousal = float("nan")
        if f is not None:
            def band(lo, hi, ch):
                m = (f >= lo) & (f < hi)
                return p[m][:, ch].sum(axis=0)
            ears = [0, 3]
            a = band(8, 13, ears).mean(); tb = band(4, 8, ears).mean() + band(13, 30, ears).mean()
            alpha = float(np.log10(a / (tb + 1e-9)))       # eegstate と同じ α/(θ+β)
            fr = band(8, 13, [1, 2])
            asym = float(np.log(fr[1] + 1e-9) - np.log(fr[0] + 1e-9))   # FAA = ln(右α) − ln(左α)
            arousal = float(np.log10((band(13, 30, ears).mean() + 1e-9) / (a + 1e-9)))   # 耳の β/α (高ぶり)
            am = (f >= 7) & (f <= 13); pe = p[:, ears].mean(axis=1)
            k = int(np.argmax(pe[am])); side = np.r_[pe[(f >= 5) & (f < 7)], pe[(f > 13) & (f <= 15)]].mean()
            if pe[am][k] > 2 * side:
                fpk = float(f[am][k])
                self.iaf = fpk if not np.isfinite(self.iaf) else 0.8 * self.iaf + 0.2 * fpk
        # --- HEOG ---
        hv, _ = self.heog.last(int(self.fs * 6))
        heog = float(hv[-int(self.fs * 0.3):, 0].mean() - np.median(hv[:, 0])) if hv.shape[0] > self.fs else 0.0
        # 急な視線移動 (サッカード): 直近 0.1 s と 0.3〜0.4 s 前の差
        n1, n3, n4 = int(self.fs * 0.1), int(self.fs * 0.3), int(self.fs * 0.4)
        step = float(hv[-n1:, 0].mean() - hv[-n4:-n3, 0].mean()) if hv.shape[0] > n4 else 0.0
        self.last_step = step
        self.last_heog_level = float(hv[-int(self.fs * 0.2):, 0].mean()) if hv.shape[0] else 0.0
        # --- 加速度 → 傾き ---
        pitch = roll = float("nan")
        av, _ = self.acc.last(26)
        if av.shape[0] >= 5:
            ax, ay, az = av.mean(axis=0)
            pitch = float(np.degrees(np.arctan2(ax, np.hypot(ay, az))))
            roll = float(np.degrees(np.arctan2(ay, np.hypot(ax, az))))

        # --- ベースライン収集 ---
        if not self.base_ready:
            self._b["emg"].append(rms); self._b["alpha"].append(alpha); self._b["asym"].append(asym)
            self._b["arousal"].append(arousal)
            ev, _ = self.eog.last(int(self.fs * 0.1)); self._b["eog"].append(np.abs(ev).max(axis=0) if ev.size else [0, 0])
            gv, _ = self.gyro.last(5)
            if gv.size:
                self._b["gyro"].append(gv.mean(axis=0))
            if np.isfinite(pitch):
                self._b["acc"].append([pitch, roll])
            if now - (self.t_base0 or now) >= BASELINE_S:
                E = np.array(self._b["emg"]); A = np.array([v for v in self._b["alpha"] if np.isfinite(v)])
                S = np.array([v for v in self._b["asym"] if np.isfinite(v)]); O = np.array(self._b["eog"])
                self.base = {
                    "emg": np.median(E, axis=0) + 1e-3,
                    "alpha_m": float(np.median(A)) if A.size else 0.0,
                    "alpha_sd": float(max(np.std(A), 0.05)) if A.size else 0.1,
                    "asym_m": float(np.median(S)) if S.size else 0.0,
                    "asym_sd": float(max(np.std(S), 0.05)) if S.size else 0.1,
                    "ar_m": float(np.nanmedian(self._b["arousal"])) if self._b["arousal"] else 0.0,
                    "ar_sd": float(max(np.nanstd(self._b["arousal"]), 0.05)) if self._b["arousal"] else 0.1,
                    "blink_thr": float(max(60.0, 4.0 * np.median(O.max(axis=1)))) if O.size else 80.0,
                    "gyro_bias": np.median(np.array(self._b["gyro"]), axis=0) if self._b["gyro"] else np.zeros(3),
                    "acc": np.median(np.array(self._b["acc"]), axis=0) if self._b["acc"] else np.zeros(2),
                }
                self.base_ready = True
                self.on_event("baseline_done", {k: (v.tolist() if isinstance(v, np.ndarray) else v)
                                                 for k, v in self.base.items()})
            self._record(now, rms / 1.0, alpha, asym, heog, pitch, roll, relative=False, arousal=arousal)
            return

        B = self.base
        er = rms / B["emg"]
        # --- 噛みしめ (耳) / 眉上げ (額) ---
        tmp = max(er[0], er[3]); front_ok = [c for c in (1, 2) if self.quality[c] == 0] or [2]
        fr_r = float(np.mean([er[c] for c in front_ok]))
        active = 0
        if tmp > 4.0:
            active = 1
            self._jaw_hops = getattr(self, "_jaw_hops", 0) + 1
            if self._jaw_hops == 2:
                side = np.log2((er[0] + 1e-6) / (er[3] + 1e-6))
                key = "jaw_L" if side > 0.8 else ("jaw_R" if side < -0.8 else "jaw_B")
                self._event(key, 1.0, tp9=round(float(er[0]), 1), tp10=round(float(er[3]), 1))
        else:
            self._jaw_hops = 0
        if fr_r > 4.0 and fr_r > 1.8 * tmp:
            active = 1
            self._brow_hops = getattr(self, "_brow_hops", 0) + 1
            if self._brow_hops == 2:
                self._event("brow", 1.0, front=round(fr_r, 1), ears=round(float(tmp), 1))
        else:
            self._brow_hops = 0
        self.state["emg_active"] = active
        # --- 目閉じ (耳の α 比) ---
        if np.isfinite(alpha):
            z = (alpha - B["alpha_m"]) / B["alpha_sd"]; inc = alpha - B["alpha_m"]
            on = z > 1.5 and inc > 0.3
            off = z < 0.75 or inc < 0.15
            if not self.eyes_closed:
                if on and not active:
                    self._ec_since = self._ec_since or now
                    if now - self._ec_since >= 1.5:
                        self.eyes_closed = True; self._open_since = None
                        self._event("eyes", 0.5, alpha_z=round(float(z), 2))
                else:
                    self._ec_since = None
            else:
                if off:
                    self._open_since = self._open_since or now
                    if now - self._open_since >= 1.0:
                        self.eyes_closed = False; self._ec_since = None
                        self.on_event("eyes_open", {"alpha_z": round(float(z), 2)})
                else:
                    self._open_since = None
        # --- 視線 ---
        if self.gaze_sign is not None and not active:
            if abs(step) > self.gaze_thr and now - self._gaze_t > 0.5:
                self._gaze_t = now
                d = int(np.sign(step * self.gaze_sign))
                new = int(np.clip(self.gaze_pos + d, -1, 1))
                if new != self.gaze_pos:
                    self.gaze_pos = new
                    key = {-1: "gaze_L", 0: "gaze_C", 1: "gaze_R"}[new]
                    self.flash[key] = now
                    self.on_event(key, {"step": round(step)})
            elif self.gaze_pos != 0 and now - self._gaze_t > 5.0:
                self.gaze_pos = 0          # 5 秒動きが無ければ正面に戻ったとみなす
        self.state["gaze"] = {-1: "gaze_L", 0: None, 1: "gaze_R"}[self.gaze_pos]
        # --- 頭の動き (ジャイロ) ---
        gv, _ = self.gyro.last(int(52 * 1.5))
        moving = False
        if gv.shape[0] > 20:
            g = gv - B["gyro_bias"]
            g = np.apply_along_axis(lambda v: np.convolve(v, np.ones(3) / 3, mode="same"), 0, g)
            energy = np.sqrt((g ** 2).mean(axis=0))
            moving = bool(energy.max() > 15)
            ax_i = int(np.argmax(energy))
            v = g[:, ax_i]; strong = v[np.abs(v) > 40]
            if strong.size >= 4 and np.abs(v).max() > 60:
                flips = int(np.sum(np.diff(np.sign(strong)) != 0))
                if flips >= 1:
                    self._event(self.axis_map.get(ax_i, "roll"), 2.5, axis="xyz"[ax_i], peak=round(float(np.abs(v).max())))
        self.state["still"] = (not moving) and (not active)
        # --- 傾き (加速度) ---
        tilt = None
        if np.isfinite(roll):
            d_roll = roll - B["acc"][1]; d_pitch = pitch - B["acc"][0]
            if abs(d_roll) > 15:
                tilt = "右" if d_roll > 0 else "左"
            elif abs(d_pitch) > 15:
                tilt = "前" if d_pitch < 0 else "後"
        self.state["tilt"] = tilt
        # 噛みしめ・眉上げ・目閉じの間は感情マップを止める (筋電と α が混ざるため)
        self.state["emotion_valid"] = (not active) and (not self.eyes_closed)
        self._record(now, er, alpha, asym, heog, pitch, roll, relative=True, arousal=arousal)

    def _record(self, now, er, alpha, asym, heog, pitch, roll, relative: bool, arousal: float = float("nan")) -> None:
        h = self.hist
        h["t"].append(now)
        for i in range(4):
            h["emg%d" % i].append(float(np.log10(max(er[i], 1e-3))) if relative else float("nan"))
        B = self.base
        h["alpha"].append((alpha - B["alpha_m"]) / B["alpha_sd"] if relative and np.isfinite(alpha) else float("nan"))
        h["asym"].append((asym - B["asym_m"]) / B["asym_sd"] if relative and np.isfinite(asym) else float("nan"))
        h["arousal"].append((arousal - B["ar_m"]) / B["ar_sd"] if relative and np.isfinite(arousal) else float("nan"))
        h["heog"].append(heog); h["pitch"].append(pitch); h["roll"].append(roll)


class ExtrasView(QtWidgets.QMainWindow):
    def __init__(self, inlets: Inlets, log_path: Optional[Path]):
        super().__init__()
        self.inl = inlets
        self.log = log_path.open("a", encoding="utf-8") if log_path else None
        self.events: deque = deque(maxlen=200)
        self.ex = Extras(inlets.fs, self._on_event)
        self.calib = None
        self.setWindowTitle("eegstate — 実験用ビューア (まばたき・噛みしめ・眠気 以外)")
        self.resize(1450, 900)
        pg.setConfigOptions(antialias=True, background="#0f1115", foreground="#d1d5db")
        self._build()
        t1 = QtCore.QTimer(self); t1.timeout.connect(self._pump); t1.start(20)
        t2 = QtCore.QTimer(self); t2.timeout.connect(self._tick); t2.start(100)
        self._timers = (t1, t2)

    # ------------------------------------------------------------------
    def _build(self) -> None:
        w = QtWidgets.QWidget(); self.setCentralWidget(w)
        w.setStyleSheet("background:#0f1115; color:#e5e7eb;")
        root = QtWidgets.QHBoxLayout(w)
        glw = pg.GraphicsLayoutWidget(); root.addWidget(glw, stretch=3)

        def mk(row, title, ylabel, yr=None):
            p = glw.addPlot(row=row, col=0); p.setTitle(title, size="10pt"); p.setLabel("left", ylabel)
            p.showGrid(x=False, y=True, alpha=0.15); p.setXRange(-HIST_S, 0); p.setMouseEnabled(x=False, y=True)
            if yr:
                p.setYRange(*yr)
            p.addLegend(offset=(5, 2), labelTextSize="8pt")
            return p
        self.p_gyro = mk(0, "ジャイロ (頭の回転, 度/秒)", "dps", (-150, 150))
        self.c_gyro = [self.p_gyro.plot(pen=pg.mkPen(AX_COLORS[i], width=1.5), name="xyz"[i]) for i in range(3)]
        self.p_tilt = mk(1, "傾き (加速度, 度)", "度", (-45, 45))
        self.c_pitch = self.p_tilt.plot(pen=pg.mkPen("#f87171", width=2), name="前後")
        self.c_roll = self.p_tilt.plot(pen=pg.mkPen("#60a5fa", width=2), name="左右")
        self.p_emg = mk(2, "筋電 20〜45 Hz (ベースライン比, log10)  4倍 = 0.6 で検出", "log10 倍", (-0.5, 2))
        self.c_emg = [self.p_emg.plot(pen=pg.mkPen(CH_COLORS[i], width=1.5), name=CH[i]) for i in range(4)]
        self.p_emg.addItem(pg.InfiniteLine(pos=np.log10(4), angle=0, pen=pg.mkPen("#9ca3af", style=QtCore.Qt.PenStyle.DashLine)))
        self.p_eog = mk(3, "額の眼電 (まばたき・ウインク, µV)", "µV", (-300, 300))
        self.c_eog = [self.p_eog.plot(pen=pg.mkPen(CH_COLORS[i], width=1.5), name=CH[i]) for i in (1, 2)]
        self.p_heog = mk(4, "視線 (AF8−AF7 の遅い成分, µV)  g で較正", "µV", (-200, 200))
        self.c_heog = self.p_heog.plot(pen=pg.mkPen("#14b8a6", width=2), name="AF8−AF7")
        self.p_alpha = mk(5, "α比 (耳, 目閉じ) と 額の左右 α 差 (感情の参考値) — z スコア", "z", (-4, 6))
        self.c_alpha = self.p_alpha.plot(pen=pg.mkPen("#a78bfa", width=2), name="α比 (耳)")
        self.c_asym = self.p_alpha.plot(pen=pg.mkPen("#facc15", width=1, style=QtCore.Qt.PenStyle.DashLine), name="左右α差 (参考)")
        self.p_alpha.addItem(pg.InfiniteLine(pos=1.5, angle=0, pen=pg.mkPen("#a78bfa", style=QtCore.Qt.PenStyle.DotLine)))
        for i in range(6):
            glw.ci.layout.setRowStretchFactor(i, 1)

        side = QtWidgets.QWidget(); side.setFixedWidth(430); root.addWidget(side)
        sl = QtWidgets.QVBoxLayout(side)
        self.lbl_status = QtWidgets.QLabel(""); self.lbl_status.setWordWrap(True)
        self.lbl_status.setStyleSheet("font-size:13px;")
        sl.addWidget(self.lbl_status)
        self.bar = QtWidgets.QProgressBar(); self.bar.setRange(0, 100); self.bar.setFormat("ベースライン %p% (目を開けて静止)")
        sl.addWidget(self.bar)
        grid = QtWidgets.QGridLayout(); sl.addLayout(grid)
        self.tiles: Dict[str, QtWidgets.QLabel] = {}
        for i, (key, name, col) in enumerate(TILES):
            lb = QtWidgets.QLabel(name); lb.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter); lb.setMinimumHeight(46)
            grid.addWidget(lb, i // 3, i % 3); self.tiles[key] = lb
        self.lbl_nums = QtWidgets.QLabel(""); self.lbl_nums.setStyleSheet("font-size:14px;"); self.lbl_nums.setWordWrap(True)
        sl.addWidget(self.lbl_nums)
        # 感情マップ (お遊び): 横 = 額の左右 α 差 (FAA), 縦 = 耳の β/α。どちらもベースラインからの z
        self.p_emo = pg.PlotWidget(); self.p_emo.setFixedHeight(260)
        pe = self.p_emo.getPlotItem()
        pe.setTitle("感情マップ (参考・お遊び)", size="10pt"); pe.setXRange(-3, 3); pe.setYRange(-3, 3)
        pe.setMouseEnabled(x=False, y=False); pe.hideButtons(); pe.showGrid(x=True, y=True, alpha=0.15)
        pe.setLabel("bottom", "← 回避・ネガティブ寄り　　接近・ポジティブ寄り →")
        pe.setLabel("left", "← 落ち着き　高ぶり →")
        for x0, y0, txt in ((2.2, 2.6, "わくわく"), (-2.2, 2.6, "いらいら"), (-2.2, -2.6, "しょんぼり"), (2.2, -2.6, "ゆったり")):
            ti = pg.TextItem(txt, color="#6b7280", anchor=(0.5, 0.5)); pe.addItem(ti); ti.setPos(x0, y0)
        pe.addItem(pg.InfiniteLine(pos=0, angle=0, pen=pg.mkPen("#374151")))
        pe.addItem(pg.InfiniteLine(pos=0, angle=90, pen=pg.mkPen("#374151")))
        self.emo_trail = pg.ScatterPlotItem(size=5, pen=None)
        self.emo_dot = pg.ScatterPlotItem(size=18, pen=pg.mkPen("#ffffff", width=2))
        pe.addItem(self.emo_trail); pe.addItem(self.emo_dot)
        sl.addWidget(self.p_emo)
        self.lbl_emo = QtWidgets.QLabel(""); self.lbl_emo.setWordWrap(True); self.lbl_emo.setStyleSheet("color:#9ca3af; font-size:11px;")
        sl.addWidget(self.lbl_emo)
        sl.addWidget(QtWidgets.QLabel("イベント"))
        self.list = QtWidgets.QListWidget(); sl.addWidget(self.list, stretch=1)
        hl = QtWidgets.QLabel("r:ベースライン取り直し  g:視線の較正  h:頭の動きの較正  f:全画面  q:終了\n"
                              "実体は眼電・筋電・頭の動き。脳波は 目閉じ(α) と α ピーク だけ")
        hl.setStyleSheet("color:#9ca3af; font-size:11px;"); sl.addWidget(hl)

    # ------------------------------------------------------------------
    def _on_event(self, key: str, vals: dict) -> None:
        name = dict((k, n) for k, n, _ in TILES).get(key, key)
        label = {"eyes_open": "目を開けた", "baseline_done": "ベースライン完了", "gaze_C": "視線 正面",
                 "gaze_calib": "視線の較正", "head_calib": "頭の動きの較正"}.get(key, name)
        self.events.appendleft("%s  %s" % (time.strftime("%H:%M:%S"), label))
        self.list.insertItem(0, "%s  %s  %s" % (time.strftime("%H:%M:%S"), label,
                                                "" if key == "baseline_done" else json.dumps(vals, ensure_ascii=False)))
        if self.log:
            self.log.write(json.dumps({"wall": time.time(), "event": key, **({} if key == "baseline_done" else vals)},
                                      ensure_ascii=False) + "\n")
            self.log.flush()
        if self.calib:
            self.calib.setdefault("events", []).append(key)

    def _pump(self) -> None:
        c = self.inl.pull(self.inl.eeg)
        if c is not None:
            self.ex.push_eeg(c[0][:, self.inl.idx], c[1])
        a = self.inl.pull(self.inl.acc)
        if a is not None:
            self.ex.push_acc(*a)
        g = self.inl.pull(self.inl.gyro)
        if g is not None:
            self.ex.push_gyro(*g)

    def _tick(self) -> None:
        ex = self.ex
        ex.tick()
        self._calib_step()
        now = ex.now
        if not ex.hist["t"]:
            self.lbl_status.setText("データ待ち…"); return
        t = np.array(ex.hist["t"]) - now
        for i in range(4):
            self.c_emg[i].setData(t, np.array(ex.hist["emg%d" % i]))
        self.c_alpha.setData(t, np.array(ex.hist["alpha"])); self.c_asym.setData(t, np.array(ex.hist["asym"]))
        self.c_heog.setData(t, np.array(ex.hist["heog"]))
        self.c_pitch.setData(t, np.array(ex.hist["pitch"])); self.c_roll.setData(t, np.array(ex.hist["roll"]))
        gv, gt = ex.gyro.last(int(52 * HIST_S))
        if gv.shape[0]:
            bias = ex.base.get("gyro_bias", np.zeros(3)) if ex.base_ready else np.zeros(3)
            for i in range(3):
                self.c_gyro[i].setData(gt - now, gv[:, i] - bias[i])
        ev, et = ex.eog.last(int(ex.fs * HIST_S))
        if ev.shape[0]:
            step = 4
            for j in range(2):
                self.c_eog[j].setData(et[::step] - now, ev[::step, j])
        # タイル
        for key, name, col in TILES:
            lb = self.tiles[key]
            on = now - ex.flash.get(key, -1e9) < FLASH_S
            txt = name
            if key == "eyes":
                on = ex.eyes_closed
            elif key in ("gaze_L", "gaze_R"):
                on = on or ex.state.get("gaze") == key
                if ex.gaze_sign is None:
                    txt = name + "\n(g で較正)"
            elif key == "still":
                on = bool(ex.state.get("still"))
            elif key == "tilt":
                tl = ex.state.get("tilt"); on = tl is not None; txt = "傾き %s" % (tl or "—")
            elif key in ("wink_L", "wink_R") and ex.quality[1] != 0:
                txt = name + "\n(AF7 が良でない)"
            lb.setText(txt)
            lb.setStyleSheet(("background:%s; color:white; border-radius:8px; font-weight:bold; font-size:15px;" % col)
                             if on else "background:#1f2937; color:#6b7280; border-radius:8px; font-size:13px;")
        q = " ".join("%s:%s" % (CH[i], "良可不"[ex.quality[i]]) for i in range(4))
        self.lbl_status.setText("電極 %s   %s" % (q, "ACC/GYRO あり" if self.inl.acc and self.inl.gyro else "ACC/GYRO なし"))
        self.bar.setValue(int(100 * ex.baseline_progress()))
        h = ex.hist
        asym_txt = "AF7 が良でないため無効" if ex.quality[1] != 0 else ("%+.1f (+ = 右α多め = 左額が活発 = 接近・ポジティブ寄り、と言われる。根拠は弱い)" % h["asym"][-1]
                                                              if np.isfinite(h["asym"][-1]) else "—")
        self._update_emotion()
        self.lbl_nums.setText("α ピーク: %s\n頭の傾き: 前後 %s / 左右 %s\n感情 (参考): %s" % (
            "%.1f Hz" % ex.iaf if np.isfinite(ex.iaf) else "— (目を閉じると出やすい)",
            "%+.0f°" % h["pitch"][-1] if np.isfinite(h["pitch"][-1]) else "—",
            "%+.0f°" % h["roll"][-1] if np.isfinite(h["roll"][-1]) else "—", asym_txt))

    def _update_emotion(self) -> None:
        ex = self.ex; h = ex.hist
        if not ex.base_ready or not h["t"]:
            self.lbl_emo.setText("ベースライン後に表示"); return
        n = 60   # 直近 6 秒の軌跡
        ar = np.array(list(h["arousal"])[-n:], dtype=float)
        va = np.array(list(h["asym"])[-n:], dtype=float)
        va_ok = ex.quality[1] == 0 and ex.quality[2] == 0
        if not va_ok:
            va = np.zeros_like(va)
        sm = lambda v: np.convolve(np.nan_to_num(v), np.ones(10) / 10, mode="valid") if v.size >= 10 else v
        xs, ys = np.clip(sm(va), -3, 3), np.clip(sm(ar), -3, 3)
        if xs.size:
            alpha = np.linspace(40, 200, xs.size).astype(int)
            self.emo_trail.setData(xs, ys, brush=[pg.mkBrush(250, 204, 21, a) for a in alpha])
            valid = bool(ex.state.get("emotion_valid", True))
            col = "#facc15" if (va_ok and valid) else "#6b7280"
            self.emo_dot.setData([xs[-1]], [ys[-1]], brush=pg.mkBrush(col))
        notes = []
        if not va_ok:
            notes.append("左右の軸: 額の電極 (AF7/AF8) が両方「良」でないため 0 に固定")
        if not ex.state.get("emotion_valid", True):
            notes.append("噛みしめ・眉上げ・目閉じ中は筋電/α が混ざるので灰色")
        notes.append("左右 = 額の左右 α 差 (FAA)、上下 = 耳の β/α。研究でも個人差が大きく、当たるとは限らない")
        self.lbl_emo.setText("\n".join(notes))

    # ------------------------------------------------------------------
    # 較正 (声の指示で窓を取り、符号や軸を決める)
    def _start_calib(self, kind: str) -> None:
        if not self.ex.base_ready:
            say("先にベースラインを取ります。目を開けて静止してください"); return
        if kind == "gaze":
            steps = [(0.0, "正面を見てください", "front"), (3.0, "左を見てください", "left"), (6.0, "正面", "front2"),
                     (9.0, "右を見てください", "right"), (12.0, "正面に戻ってください", "end"), (13.0, None, "done")]
        else:
            steps = [(0.0, "うなずいてください", "nod"), (4.0, "首を横に振ってください", "shake"),
                     (8.0, "首を左右に傾けてください", "roll"), (12.0, "止めてください", "end"), (12.5, None, "done")]
        self.calib = {"kind": kind, "t0": self.ex.now, "steps": steps, "i": 0, "data": {}}

    def _calib_step(self) -> None:
        for item in list(getattr(self, "auto_wall", [])):
            kind, at = item
            if self.ex.now >= at:
                self.auto_wall.remove(item); self._start_calib(kind)
        c = self.calib
        if not c:
            return
        el = self.ex.now - c["t0"]
        while c["i"] < len(c["steps"]) and el >= c["steps"][c["i"]][0]:
            _, text, tag = c["steps"][c["i"]]
            if text:
                say(text)
            c["cur"] = tag; c["cur_t"] = self.ex.now; c["i"] += 1
        tag = c.get("cur")
        if tag and tag not in ("end", "done") and self.ex.now - c["cur_t"] > 1.2:
            if c["kind"] == "gaze":
                c["data"].setdefault(tag, []).append(self.ex.last_heog_level)
            else:
                gv, _ = self.ex.gyro.last(5)
                if gv.size:
                    c["data"].setdefault(tag, []).append(np.abs(gv - self.ex.base["gyro_bias"]).mean(axis=0))
        if tag == "done":
            d = c["data"]
            if c["kind"] == "gaze" and d.get("left") and d.get("right") and (d.get("front") or d.get("front2")):
                front = float(np.median((d.get("front") or []) + (d.get("front2") or [])))
                l = float(np.median(d["left"])) - front
                r = float(np.median(d["right"])) - front
                if np.sign(l) != np.sign(r) and min(abs(l), abs(r)) > 10:
                    self.ex.gaze_sign = -float(np.sign(l))          # 左を見た変化 → 負 (左)
                    self.ex.gaze_thr = max(15.0, 0.5 * min(abs(l), abs(r)))
                    self.ex.gaze_pos = 0
                    self.ex._gaze_t = self.ex.now + 1.5   # 較正の最後の「正面に戻る」動きを拾わない
                    say("視線の較正が終わりました")
                else:
                    say("視線の較正に失敗しました。左のおでこの接触を確かめて、もう一度 g を押してください")
                self._on_event("gaze_calib", {"left": round(l), "right": round(r),
                                              "thr": round(self.ex.gaze_thr), "ok": self.ex.gaze_sign is not None})
            elif c["kind"] == "head" and all(d.get(k) for k in ("nod", "shake", "roll")):
                m = {}
                for k in ("nod", "shake", "roll"):
                    m[int(np.argmax(np.mean(d[k], axis=0)))] = k
                if len(m) == 3:
                    self.ex.axis_map = m
                self._on_event("head_calib", {"axis_map": {"xyz"[a]: k for a, k in m.items()}})
                say("頭の動きの較正が終わりました")
            self.calib = None

    def keyPressEvent(self, ev) -> None:  # noqa: N802
        k = ev.text().lower()
        if k == "q":
            self.close()
        elif k == "r":
            self.ex.reset_baseline(); say("ベースラインを取り直します。目を開けて静止してください")
        elif k == "g":
            self._start_calib("gaze")
        elif k == "h":
            self._start_calib("head")
        elif k == "f":
            self.showNormal() if self.isFullScreen() else self.showFullScreen()
        super().keyPressEvent(ev)

    def closeEvent(self, ev) -> None:  # noqa: N802
        for t in self._timers:
            t.stop()
        if self.log:
            self.log.close()
        super().closeEvent(ev)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lsl-name", default="Muse")
    ap.add_argument("--log", default=str(ROOT / "logs" / ("extras_%s.jsonl" % time.strftime("%Y%m%d_%H%M"))))
    ap.add_argument("--snapshot", help="(テスト用) 指定秒後に PNG 保存して終了")
    ap.add_argument("--after", type=float, default=30.0)
    ap.add_argument("--auto-calib", default="", help="(テスト用) 'gaze@20,head@40' のように較正を自動開始")
    ap.add_argument("--mute", action="store_true", help="(テスト用) 読み上げない")
    ap.add_argument("--auto-calib-wall", default="", help="(テスト用) 'gaze@<epoch秒>' データの時刻がこれを過ぎたら較正開始")
    a = ap.parse_args()
    global MUTE
    MUTE = a.mute
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    inl = Inlets(a.lsl_name)
    win = ExtrasView(inl, Path(a.log) if a.log else None)
    win.show()
    win.auto_wall = [(k, float(t)) for k, t in (x.split("@") for x in filter(None, a.auto_calib_wall.split(",")))]
    for part in filter(None, a.auto_calib.split(",")):
        kind, at = part.split("@")
        QtCore.QTimer.singleShot(int(float(at) * 1000), lambda k=kind: win._start_calib(k))
    if a.snapshot:
        def snap():
            win.grab().save(a.snapshot); print("saved", a.snapshot); win.close()
        QtCore.QTimer.singleShot(int(a.after * 1000), snap)
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
