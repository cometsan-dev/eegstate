"""入力ソース: LSL (BlueMuse / muselsl) / CSV 再生 / シミュレータ。

どれも同じ API:
    src.start(); x, ts = src.read()  # (n, 4) µV と (n,) 秒。無ければ None
    src.stop()
"""
from __future__ import annotations

import csv
import math
import time
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np
from scipy import signal

from .processing import CHANNELS

Chunk = Optional[Tuple[np.ndarray, np.ndarray]]


class BaseSource:
    fs: float = 256.0
    channel_names: List[str] = list(CHANNELS)

    def start(self) -> None:  # pragma: no cover - interface
        pass

    def stop(self) -> None:  # pragma: no cover - interface
        pass

    def read(self, n_samples: Optional[int] = None) -> Chunk:  # pragma: no cover - interface
        raise NotImplementedError

    def info(self) -> str:
        return "%s fs=%.0f ch=%s" % (type(self).__name__, self.fs, ",".join(self.channel_names))


# ----------------------------------------------------------------------------
# LSL
# ----------------------------------------------------------------------------
class LSLSource(BaseSource):
    """BlueMuse / muselsl が出す type='EEG' の LSL ストリームを読む。

    Muse 2016 は 5ch (TP9, AF7, AF8, TP10, Right AUX) で来るので、ラベルを見て
    4ch に並べ替える。ラベルが無ければ先頭 4ch を使う。
    """

    def __init__(self, stream_type: str = "EEG", name: Optional[str] = None, timeout: float = 10.0,
                 use_aux: bool = False):
        self.stream_type = stream_type
        self.name = name
        self.timeout = timeout
        self.use_aux = use_aux
        self.inlet = None
        self.idx: List[int] = [0, 1, 2, 3]
        self.stream_name = ""

    def start(self) -> None:
        if self.inlet is not None:
            return  # 二重 start しない
        try:
            from pylsl import StreamInlet, resolve_byprop  # 遅延 import (sim/replay は pylsl 不要)
        except ImportError as e:  # pragma: no cover
            raise RuntimeError("pylsl が入っていません: pip install pylsl") from e
        prop, val = ("name", self.name) if self.name else ("type", self.stream_type)
        streams = resolve_byprop(prop, val, timeout=self.timeout)
        if not streams:
            raise RuntimeError(
                "LSL の EEG ストリームが見つかりません。先に BlueMuse で Start streaming するか、"
                "`muselsl stream` を起動してください。")
        self.inlet = StreamInlet(streams[0], max_chunklen=12)
        info = self.inlet.info()
        self.stream_name = info.name()
        self.fs = float(info.nominal_srate()) or 256.0
        n_ch = info.channel_count()
        labels: List[str] = []
        try:
            ch = info.desc().child("channels").child("channel")
            for _ in range(n_ch):
                labels.append(ch.child_value("label"))
                ch = ch.next_sibling()
        except Exception:
            labels = []
        norm = [l.strip().upper().replace(" ", "") for l in labels]
        idx = []
        for want in CHANNELS:
            if want.upper() in norm:
                idx.append(norm.index(want.upper()))
        if len(idx) == 4:
            self.idx = idx
        else:
            self.idx = list(range(min(4, n_ch)))
        if self.use_aux and n_ch >= 5:
            self.idx = self.idx + [4]
            self.channel_names = list(CHANNELS) + ["AUX"]
        self._labels = labels

    def read(self, n_samples: Optional[int] = None) -> Chunk:
        if self.inlet is None:
            return None
        samples, ts = self.inlet.pull_chunk(timeout=0.0, max_samples=4096)
        if not samples:
            return None
        x = np.asarray(samples, dtype=np.float64)[:, self.idx]
        return x, np.asarray(ts, dtype=np.float64)

    def stop(self) -> None:
        if self.inlet is not None:
            try:
                self.inlet.close_stream()
            except Exception:
                pass
            self.inlet = None

    def info(self) -> str:
        return "LSL '%s' fs=%.0f labels=%s -> idx=%s" % (self.stream_name, self.fs, getattr(self, "_labels", []), self.idx)


# ----------------------------------------------------------------------------
# CSV 再生 (muselsl record 形式: timestamps,TP9,AF7,AF8,TP10,Right AUX[,Marker0])
# ----------------------------------------------------------------------------
class ReplaySource(BaseSource):
    def __init__(self, path: str | Path, fs: Optional[float] = None, speed: float = 1.0,
                 loop: bool = True, realtime: bool = True):
        self.path = Path(path)
        self.speed = speed
        self.loop = loop
        self.realtime = realtime
        self.data: np.ndarray = np.zeros((0, 4))
        self.ts: np.ndarray = np.zeros(0)
        self.pos = 0
        self._wall0 = 0.0
        self._emitted = 0
        self.fs = fs or 256.0

    def start(self) -> None:
        with self.path.open(newline="", encoding="utf-8") as f:
            reader = csv.reader(f)
            header = next(reader)
            rows = [r for r in reader if r and any(c.strip() for c in r)]
        norm = [h.strip().upper().replace(" ", "") for h in header]
        col = {}
        for want in CHANNELS:
            if want.upper() in norm:
                col[want] = norm.index(want.upper())
        t_col = 0
        for cand in ("TIMESTAMPS", "TIMESTAMP", "TIME", "T"):
            if cand in norm:
                t_col = norm.index(cand)
                break
        if len(col) == 4:
            idx = [col[c] for c in CHANNELS]
        else:
            idx = [i for i in range(len(header)) if i != t_col][:4]
        arr = np.array([[float(r[i]) if r[i] not in ("", "nan") else np.nan for i in [t_col, *idx]] for r in rows])
        self.ts = arr[:, 0]
        self.data = np.nan_to_num(arr[:, 1:])
        if len(self.ts) > 1:
            d = np.diff(self.ts)
            d = d[(d > 0) & np.isfinite(d)]
            if d.size:
                self.fs = float(round(1.0 / np.median(d)))
        self.pos = 0
        self._emitted = 0
        self._wall0 = time.time()

    def read(self, n_samples: Optional[int] = None) -> Chunk:
        n_total = self.data.shape[0]
        if n_total == 0:
            return None
        if n_samples is None:
            if self.realtime:
                due = int((time.time() - self._wall0) * self.fs * self.speed) - self._emitted
                n_samples = max(0, due)
            else:
                n_samples = int(self.fs * 0.05)
        if n_samples <= 0:
            return None
        out_x, out_t = [], []
        remaining = n_samples
        while remaining > 0:
            if self.pos >= n_total:
                if not self.loop:
                    break
                self.pos = 0
            k = min(remaining, n_total - self.pos)
            out_x.append(self.data[self.pos:self.pos + k])
            # 再生時刻は壁時計基準で連続させる
            t = self._wall0 + (self._emitted + np.arange(k)) / (self.fs * self.speed)
            out_t.append(t)
            self.pos += k
            self._emitted += k
            remaining -= k
        if not out_x:
            return None
        return np.vstack(out_x), np.concatenate(out_t)

    def info(self) -> str:
        return "Replay %s fs=%.0f n=%d speed=%.1fx loop=%s" % (self.path.name, self.fs, self.data.shape[0], self.speed, self.loop)


# ----------------------------------------------------------------------------
# シミュレータ
# ----------------------------------------------------------------------------
class SimSource(BaseSource):
    """状態を切り替えられる合成 EEG。Muse が届く前のパイプライン検証用。

    state: relax / neutral / focus / drowsy
    eyes_closed: True で TP9/TP10 の α が跳ねる
    blink() / double_blink() / jaw(dur) でイベントを入れる
    bad_channels: {0..3} で電極不良 (フラット) を再現
    """

    STATES = ("relax", "neutral", "focus", "drowsy")

    def __init__(self, fs: float = 256.0, seed: Optional[int] = 0, realtime: bool = True):
        self.fs = fs
        self.rng = np.random.default_rng(seed)
        self.realtime = realtime
        self.state = "neutral"
        self.eyes_closed = False
        self.natural_blinks = True
        self.line_noise_uv = 4.0
        self.bad_channels: set = set()
        self.noisy_channels: set = set()
        self._t = 0.0           # シミュレーション時刻 (サンプル単位で進む)
        self._wall0 = 0.0
        self._emitted = 0
        self._blinks: List[float] = []      # 開始時刻
        self._jaws: List[Tuple[float, float]] = []  # (開始, 終了)
        self._next_natural = 3.0
        self._phase = np.zeros(3)  # theta, alpha, beta
        self._freq = np.array([6.0, 10.0, 20.0])
        sos = signal.butter(2, 2.0, btype="lowpass", fs=fs, output="sos")
        self._slow = [signal.sosfilt_zi(sos) for _ in range(4)]
        self._slow_sos = sos
        self._emg_sos = signal.butter(4, (20.0, min(120.0, fs / 2 - 1)), btype="bandpass", fs=fs, output="sos")
        self._emg_zi = [signal.sosfilt_zi(self._emg_sos) for _ in range(4)]

    # --- 操作 ---
    def blink(self) -> None:
        self._blinks.append(self._t + 0.05)

    def double_blink(self) -> None:
        self._blinks.append(self._t + 0.05)
        self._blinks.append(self._t + 0.40)

    def jaw(self, dur: float = 0.6) -> None:
        self._jaws.append((self._t + 0.05, self._t + 0.05 + dur))

    def set_state(self, s: str) -> None:
        if s in self.STATES:
            self.state = s

    # --- 生成 ---
    def start(self) -> None:
        self._wall0 = time.time()
        self._emitted = 0

    def read(self, n_samples: Optional[int] = None) -> Chunk:
        if n_samples is None:
            if self.realtime:
                due = int((time.time() - self._wall0) * self.fs) - self._emitted
                n_samples = max(0, min(due, int(self.fs)))
            else:
                n_samples = int(self.fs * 0.05)
        if n_samples <= 0:
            return None
        n = n_samples
        t = self._t + np.arange(n) / self.fs
        x = np.zeros((n, 4))

        # 背景ノイズ: 遅いゆらぎ + 白色
        for c in range(4):
            w = self.rng.standard_normal(n)
            slow, self._slow[c] = signal.sosfilt(self._slow_sos, w * 60.0, zi=self._slow[c])
            x[:, c] = slow + self.rng.standard_normal(n) * 3.0

        # リズム (位相連続)
        amp = {"theta": 4.0, "alpha_t": 8.0, "alpha_f": 4.0, "beta": 3.0}
        if self.state == "relax":
            amp["alpha_t"] *= 1.4; amp["alpha_f"] *= 1.4; amp["beta"] *= 0.6
        elif self.state == "focus":
            amp["alpha_t"] *= 0.6; amp["alpha_f"] *= 0.6; amp["beta"] *= 2.5
        elif self.state == "drowsy":
            amp["theta"] *= 3.0; amp["beta"] *= 0.7
        if self.eyes_closed:
            amp["alpha_t"] *= 4.0; amp["alpha_f"] *= 2.0
        ph = self._phase[:, None] + 2 * math.pi * self._freq[:, None] * np.arange(1, n + 1)[None, :] / self.fs
        ph += self.rng.standard_normal(ph.shape) * 0.05
        theta = np.sin(ph[0]); alpha = np.sin(ph[1]); beta = np.sin(ph[2])
        self._phase = (self._phase + 2 * math.pi * self._freq * n / self.fs) % (2 * math.pi)
        x[:, [0, 3]] += (amp["theta"] * theta + amp["alpha_t"] * alpha + amp["beta"] * beta)[:, None]
        x[:, [1, 2]] += (amp["theta"] * theta + amp["alpha_f"] * alpha + amp["beta"] * 1.3 * beta)[:, None]

        # 商用電源
        x += self.line_noise_uv * np.sin(2 * math.pi * 50.0 * t)[:, None]

        # まばたき (額に正の山 300ms)
        if self.natural_blinks and t[-1] >= self._next_natural:
            self._blinks.append(self._next_natural)
            self._next_natural += float(self.rng.uniform(3.0, 7.0))
        keep = []
        for b0 in self._blinks:
            if b0 > t[-1] + 0.05:
                keep.append(b0); continue
            u = (t - b0) / 0.3
            m = (u >= 0) & (u <= 1)
            if m.any():
                pulse = np.zeros(n); pulse[m] = 180.0 * np.sin(math.pi * u[m]) ** 2
                x[:, 1] += pulse; x[:, 2] += pulse * 0.9; x[:, 0] += pulse * 0.15; x[:, 3] += pulse * 0.15
            if b0 + 0.3 > t[0]:
                keep.append(b0)
        self._blinks = keep

        # 噛みしめ (広帯域の筋電, 耳の後ろに強い)
        keep_j = []
        for j0, j1 in self._jaws:
            m = (t >= j0) & (t <= j1)
            if m.any():
                for c, g in zip(range(4), (1.0, 0.4, 0.4, 1.0)):
                    w = self.rng.standard_normal(n) * 160.0 * g
                    e, self._emg_zi[c] = signal.sosfilt(self._emg_sos, w, zi=self._emg_zi[c])
                    x[m, c] += e[m]
            if j1 > t[-1]:
                keep_j.append((j0, j1))
        self._jaws = keep_j

        # 電極不良
        for c in self.bad_channels:
            x[:, c] = self.rng.standard_normal(n) * 0.05
        for c in self.noisy_channels:
            x[:, c] += self.rng.standard_normal(n) * 300.0

        self._t += n / self.fs
        self._emitted += n
        ts = self._wall0 + t if self.realtime else t
        return x, ts

    def info(self) -> str:
        return "Sim fs=%.0f state=%s eyes_closed=%s" % (self.fs, self.state, self.eyes_closed)


def make_source(kind: str, **kw) -> BaseSource:
    kind = kind.lower()
    if kind == "sim":
        return SimSource(**{k: v for k, v in kw.items() if k in ("fs", "seed", "realtime")})
    if kind == "lsl":
        return LSLSource(**{k: v for k, v in kw.items() if k in ("stream_type", "name", "timeout", "use_aux")})
    if kind == "replay":
        return ReplaySource(**{k: v for k, v in kw.items() if k in ("path", "fs", "speed", "loop", "realtime")})
    raise ValueError("unknown source: %s" % kind)
