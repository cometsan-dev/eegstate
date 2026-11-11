"""Muse の噛みしめ・まばたき・頭の向きを、マイクラ操作用に取り出す部品 (gyro_look.py から使う)。

  噛みしめ  : 耳 (TP9/TP10) の筋電 20〜45 Hz が、起動直後の基準の jaw_on 倍を超えたら ON、jaw_off 倍を下回ったら OFF
  まばたき  : 額 (AF8、AF7 は接触が「良」のときだけ) の眼電の山。2 回続けたら (0.15〜0.8 秒差) 二回まばたき
  頭の向き  : ジャイロの角速度を積分した「正面からのずれ」。二回まばたきで今の向きを正面にする

頭を振っている最中は、筋電・眼電に動きのノイズが乗るので、噛みしめの開始とまばたきを数えない。
実体は筋電・眼電で、脳波ではない。
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import numpy as np
from scipy import signal

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from eegstate.processing import OnlineSOS  # noqa: E402

CH = ["TP9", "AF7", "AF8", "TP10"]
BASE_S = 8.0           # 起動直後にこの秒数で基準を取る (噛みしめず、まばたきは普通に)


class EEGInlet:
    def __init__(self, name: str, timeout: float = 5.0):
        import pylsl
        if sys.platform == "win32":            # muselsl と BlueMuse の両方を探す (tools/win_compat.py)
            from win_compat import resolve_stream
            s = resolve_stream(name, "EEG", timeout)
        else:
            s = pylsl.resolve_bypred("name='%s' and type='EEG'" % name, 1, timeout)
        if not s:
            raise RuntimeError("LSL の EEG ストリーム (name=%s) が見つかりません" % name)
        self.inlet = pylsl.StreamInlet(s[0], max_chunklen=12)
        info = self.inlet.info()
        self.fs = float(info.nominal_srate()) or 256.0
        labels = []
        ch = info.desc().child("channels").child("channel")
        for _ in range(info.channel_count()):
            labels.append(ch.child_value("label").strip().upper().replace(" ", ""))
            ch = ch.next_sibling()
        self.idx = [labels.index(c) for c in CH] if all(c in labels for c in CH) else [0, 1, 2, 3]

    def pull(self):
        d, ts = self.inlet.pull_chunk(timeout=0.0, max_samples=4096)
        if not d:
            return None, None
        return np.asarray(d, dtype=float)[:, self.idx], np.asarray(ts, dtype=float)


class Ring:
    def __init__(self, n: int, ch: int):
        self.x = np.zeros((n, ch)); self.n = 0; self.cap = n

    def add(self, x: np.ndarray) -> None:
        k = x.shape[0]
        if k >= self.cap:
            self.x[:] = x[-self.cap:]; self.n = self.cap; return
        self.x = np.roll(self.x, -k, axis=0); self.x[-k:] = x; self.n = min(self.cap, self.n + k)

    def last(self, k: int) -> np.ndarray:
        return self.x[self.cap - min(k, self.n):]


@dataclass
class DetCfg:
    jaw_on: float = 4.0        # 噛みしめ ON: 筋電が基準の何倍か
    jaw_off: float = 2.5       # OFF に戻る倍率
    jaw_on_s: float = 0.10     # ON までに超え続ける秒
    jaw_off_s: float = 0.20    # OFF までに下回り続ける秒
    blink_min_uv: float = 60.0
    dbl_min_s: float = 0.15    # 二回まばたきの間隔 (下限・上限)
    dbl_max_s: float = 0.80
    dbl_min_uv: float = 100.0  # 二回まばたきは 2 回とも これ以上の強さ (普段のまばたきは中央値 95 µV、意識したものは 150〜350)


class Detectors:
    """push(x, t, moving) を呼ぶたびに、起きたことを [(種類, 値)] で返す。
    種類: "jaw_down" / "jaw_up" / "blink" / "double_blink" / "baseline_done"
    """

    def __init__(self, fs: float, notch: float = 50.0, cfg: Optional[DetCfg] = None):
        self.fs = fs
        self.cfg = cfg or DetCfg()
        b, a = signal.iirnotch(notch, 30.0, fs=fs)
        self.f_notch = OnlineSOS(signal.tf2sos(b, a), 4)
        self.f_hp = OnlineSOS(signal.butter(2, 0.3, btype="highpass", fs=fs, output="sos"), 4)
        self.f_emg = OnlineSOS(signal.butter(4, (20.0, 45.0), btype="bandpass", fs=fs, output="sos"), 4)
        self.f_eog = OnlineSOS(signal.butter(2, 8.0, btype="lowpass", fs=fs, output="sos"), 2)
        self.emg_sq = Ring(int(fs * 0.5), 4)
        self.clean = Ring(int(fs * 2.0), 4)      # 集中ゲージは直近 2 秒を使う
        self.raw = Ring(int(fs * 1.0), 4)
        self.now = 0.0
        self.t0: Optional[float] = None
        self._base_emg: List[np.ndarray] = []
        self._base_eog: List[float] = []
        self.base_emg: Optional[np.ndarray] = None
        self.blink_thr = 80.0
        self.quality = [2, 2, 2, 2]
        self.ratio = np.ones(4)
        self.jaw = False
        self._jaw_t = None          # 閾値を越えた/下回った時刻
        self._blink = {"above": False}
        self._last_blink = -1e9      # 二回まばたきの 1 回目の時刻
        self._last_any = -1e9        # 直近のまばたき (揺り戻しの判定用)
        self._last_sign = 0.0
        self._last_peak = 0.0
        self._q_t = 0.0
        self._hop_t = 0.0

    @property
    def ready(self) -> bool:
        return self.base_emg is not None

    def progress(self) -> float:
        if self.ready:
            return 1.0
        return 0.0 if self.t0 is None else min(1.0, (self.now - self.t0) / BASE_S)

    def reset_baseline(self) -> None:
        self.t0 = None; self.base_emg = None; self._base_emg = []; self._base_eog = []

    # ------------------------------------------------------------------
    def push(self, x: np.ndarray, t: np.ndarray, moving: bool) -> list:
        ev: list = []
        self.raw.add(x)
        xh = self.f_hp(self.f_notch(x))
        self.clean.add(xh)
        self.emg_sq.add(self.f_emg(xh) ** 2)
        eog = self.f_eog(xh[:, [1, 2]])
        self.now = float(t[-1])
        if self.t0 is None:
            self.t0 = self.now
        if self.now - self._q_t >= 0.5:
            self._q_t = self.now; self._update_quality()
        rms = np.sqrt(self.emg_sq.last(int(self.fs * 0.2)).mean(axis=0))
        if not self.ready:
            if self.now - self._hop_t >= 0.05:
                self._hop_t = self.now
                self._base_emg.append(rms)
                self._base_eog.append(float(np.abs(eog[:, 1]).max()) if eog.size else 0.0)
            if self.now - self.t0 >= BASE_S and len(self._base_emg) > 20:
                self.base_emg = np.median(np.array(self._base_emg), axis=0) + 1e-3
                self.blink_thr = float(max(self.cfg.blink_min_uv, 4.0 * np.median(self._base_eog)))
                ev.append(("baseline_done", {"emg": np.round(self.base_emg, 2).tolist(), "blink_thr": round(self.blink_thr)}))
            return ev
        # --- 噛みしめ (耳の筋電) ---
        self.ratio = rms / self.base_emg
        r = float(max(self.ratio[0], self.ratio[3]))
        c = self.cfg
        if not self.jaw:
            if r > c.jaw_on and not moving:
                self._jaw_t = self._jaw_t if self._jaw_t is not None else self.now
                if self.now - self._jaw_t >= c.jaw_on_s:
                    self.jaw = True; self._jaw_t = None
                    ev.append(("jaw_down", {"ratio": round(r, 1)}))
            else:
                self._jaw_t = None
        else:
            if r < c.jaw_off:
                self._jaw_t = self._jaw_t if self._jaw_t is not None else self.now
                if self.now - self._jaw_t >= c.jaw_off_s:
                    self.jaw = False; self._jaw_t = None
                    ev.append(("jaw_up", {"ratio": round(r, 1)}))
            else:
                self._jaw_t = None
        # --- まばたき (額の眼電) ---
        # 噛みしめていない時の筋電の上がり下がりは 8 Hz 以下の眼電にほぼ影響しないので、止めるのは噛みしめ中だけ
        ev += self._scan_blinks(eog, t, moving or self.jaw)
        return ev

    def _update_quality(self) -> None:
        w = self.clean.last(int(self.fs)); r = self.raw.last(int(self.fs))
        w = w - w.mean(axis=0)
        if w.shape[0] < self.fs // 2:
            return
        for i in range(4):
            sd = float(w[:, i].std()); rail = float(np.mean(np.abs(r[:, i]) > 900))
            self.quality[i] = 2 if (rail > 0.05 or sd > 150) else (1 if sd > 60 else 0)

    def _scan_blinks(self, f: np.ndarray, t: np.ndarray, blocked: bool) -> list:
        ev = []
        b = self._blink
        thr = self.blink_thr
        af7_ok = self.quality[1] == 0
        for (a7, a8), tt in zip(f, t):
            m = max(abs(a7) if af7_ok else 0.0, abs(a8))
            if not b["above"]:
                if m > thr:
                    b.update(above=True, t0=tt, blocked=blocked, s7=a7, s8=a8, p7=abs(a7), p8=abs(a8))
            else:
                b["blocked"] = b["blocked"] or blocked
                if abs(a7) > b["p7"]:
                    b["p7"], b["s7"] = abs(a7), a7
                if abs(a8) > b["p8"]:
                    b["p8"], b["s8"] = abs(a8), a8
                if m < 0.7 * thr:
                    b["above"] = False
                    dur = tt - b["t0"]
                    if b["blocked"] or not (0.05 <= dur <= 0.8):
                        continue
                    # 左右の額が逆向きに振れた = 視線の左右移動 (まばたきではない)
                    if af7_ok and b["s7"] * b["s8"] < 0 and min(b["p7"], b["p8"]) > 0.3 * thr:
                        continue
                    peak = max(b["p7"], b["p8"])
                    sign = float(np.sign(b["s8"] if b["p8"] >= b["p7"] or not af7_ok else b["s7"]))
                    gap = tt - self._last_any
                    # まばたきの直後に来る逆向きで小さい山は、フィルタの揺り戻し (2 回目として数えない)
                    if gap < 0.6 and sign != self._last_sign and peak < 0.8 * self._last_peak:
                        continue
                    if gap < 0.12:
                        continue
                    self._last_any, self._last_sign, self._last_peak = tt, sign, peak
                    ev.append(("blink", {"uv": round(peak)}))
                    if peak < self.cfg.dbl_min_uv:      # 弱いまばたきは二回まばたきに数えない
                        continue
                    gap2 = tt - self._last_blink
                    if self.cfg.dbl_min_s <= gap2 <= self.cfg.dbl_max_s:
                        ev.append(("double_blink", {"gap": round(float(gap2), 2), "uv": round(peak)}))
                        self._last_blink = -1e9   # 3 回目で二回目扱いにしない
                    else:
                        self._last_blink = tt
        return ev


class FocusMeter:
    """集中ゲージ: log10( β 13〜20 Hz / (θ 4〜8 + α 8〜13) ) を、接触が良い耳の電極 (TP9/TP10) で平均する。
    耳が両方だめなら額を使う (そのときは直近 2 秒にまばたきがあれば止める)。
    噛みしめ中・筋電が高い・頭を振っている間は止める (値を更新しない)。
    β の上を 20 Hz で切るのは、それより上は筋電が乗りやすいため。

    較正: ぼんやり と 集中 (暗算) の値を集め、その間に ON/OFF の閾値を置く。
    暗算で値が下がる人もいる (θ や、内側に注意を向けたときの α が増える)。向きは較正で決まり、どちらでも使える。
    """

    def __init__(self, fs: float, tau_s: float = 2.0):
        self.fs = fs
        self.tau = tau_s
        self.value = float("nan")     # 平滑化した値
        self.raw = float("nan")
        self.frozen = True
        self.chans = ""
        self.on = False
        self.calib: Optional[dict] = None
        self.collect: Optional[list] = None
        self._t = 0.0

    def set_calib(self, rest: float, focus: float) -> dict:
        span = focus - rest
        self.calib = {"rest": rest, "focus": focus, "on": rest + 0.6 * span, "off": rest + 0.35 * span}
        return self.calib

    def level(self) -> float:
        """ぼんやり = 0、集中 = 1 になるように並べた今の値 (較正前は nan)。"""
        c = self.calib
        if not c or not np.isfinite(self.value) or c["focus"] == c["rest"]:
            return float("nan")
        return float((self.value - c["rest"]) / (c["focus"] - c["rest"]))

    def update(self, det: "Detectors", moving: bool) -> list:
        now = det.now
        if now - self._t < 0.25 or not det.ready:
            return []
        self._t = now
        w = det.clean.last(int(self.fs * 2))
        if w.shape[0] < int(self.fs * 2):
            return []
        ears = [i for i in (0, 3) if det.quality[i] == 0]
        use = ears or [i for i in (1, 2) if det.quality[i] == 0]
        blink_recent = (not ears) and (now - det._last_any < 2.0)
        emg_hi = float(max(det.ratio[0], det.ratio[3])) > det.cfg.jaw_on
        self.frozen = (not use) or det.jaw or emg_hi or moving or blink_recent
        self.chans = "+".join(["TP9", "AF7", "AF8", "TP10"][i] for i in use) if use else "-"
        if self.frozen:
            return []
        x = w[:, use] - w[:, use].mean(axis=0)
        f, p = signal.welch(x, fs=self.fs, nperseg=int(self.fs), axis=0)
        b = p[(f >= 13) & (f < 20)].sum(axis=0)
        ta = p[(f >= 4) & (f < 13)].sum(axis=0)
        self.raw = float(np.mean(np.log10((b + 1e-12) / (ta + 1e-12))))
        k = min(1.0, 0.25 / self.tau)
        self.value = self.raw if not np.isfinite(self.value) else self.value + k * (self.raw - self.value)
        if self.collect is not None:
            self.collect.append(self.raw)
        ev = []
        lv = self.level()       # ぼんやり = 0、集中 = 1。暗算で値が下がる人でも同じ向きになる
        if np.isfinite(lv):
            if not self.on and lv > 0.6:
                self.on = True; ev.append(("focus_on", {"level": round(lv, 2)}))
            elif self.on and lv < 0.35:
                self.on = False; ev.append(("focus_off", {"level": round(lv, 2)}))
        return ev


class HeadDir:
    """正面からの頭のずれ (度)。ジャイロの角速度を積分し、ゆっくり 0 に戻す (ずれの蓄積を抑える)。"""

    def __init__(self, leak_s: float = 40.0):
        self.yaw = 0.0
        self.pitch = 0.0
        self.leak_s = leak_s

    def update(self, yaw_rate: float, pitch_rate: float, dt: float) -> None:
        k = 1.0 - dt / self.leak_s
        self.yaw = float(np.clip((self.yaw + yaw_rate * dt) * k, -90, 90))
        self.pitch = float(np.clip((self.pitch + pitch_rate * dt) * k, -90, 90))

    def reset(self) -> None:
        self.yaw = self.pitch = 0.0
