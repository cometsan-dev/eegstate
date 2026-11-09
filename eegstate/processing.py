"""信号処理コア: 因果フィルタ / 帯域パワー / イベント検出 / 状態推定 / 信号品質。

すべてオンライン (チャンク逐次) で動く。GUI も CLI もこの StateEngine を使う。

座標系:
  - 入力は (n_samples, 4) の float, 単位は µV 想定 (muselsl / BlueMuse の EEG ストリーム)。
    単位が違っても比率ベースの指標はそのまま動く。絶対閾値 (まばたき振幅) は
    キャリブレーションか自動ベースラインで吸収する。
  - チャンネル順は TP9, AF7, AF8, TP10 (Muse の標準順)。
"""
from __future__ import annotations

import json
import math
import time
from collections import deque
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Deque, Dict, List, Optional, Tuple

import numpy as np
from scipy import signal

CHANNELS: List[str] = ["TP9", "AF7", "AF8", "TP10"]
BANDS: Dict[str, Tuple[float, float]] = {
    "delta": (1.0, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
    "beta": (13.0, 30.0),
    "gamma": (30.0, 45.0),
}
BAND_NAMES = list(BANDS.keys())
STATES = ["RELAX", "NEUTRAL", "FOCUS"]

TEMPORAL = [0, 3]  # TP9, TP10 (耳の後ろ: α波が出やすい)
FRONTAL = [1, 2]   # AF7, AF8 (額: まばたき/EOG が乗る)


# ----------------------------------------------------------------------------
# 設定とキャリブレーション
# ----------------------------------------------------------------------------
@dataclass
class Config:
    fs: float = 256.0
    notch_hz: float = 50.0            # 東日本 50Hz / 西日本 60Hz
    band: Tuple[float, float] = (1.0, 45.0)
    hop_s: float = 0.1                # 特徴量の更新間隔
    psd_window_s: float = 2.0         # 帯域パワーの窓長
    raw_view_s: float = 5.0           # GUI の生波形表示幅
    history_s: float = 60.0           # 指標の履歴長

    # まばたき (額の低周波の大振幅)
    blink_min_uv: float = 60.0        # これ未満の閾値にはしない
    blink_k: float = 6.0              # ベースライン |x| の何倍で検出するか
    blink_refractory_s: float = 0.25
    double_blink_window_s: float = 0.7

    # 噛みしめ (耳の後ろの 20-45Hz パワーの急増)
    jaw_k: float = 3.5                # ベースライン RMS の何倍で検出するか
    jaw_min_hops: int = 2             # 連続何ホップ超えたら確定か
    jaw_refractory_s: float = 1.0
    double_jaw_window_s: float = 1.2

    # 目閉じ (耳の後ろの α 比)
    eyes_closed_z: float = 1.5        # 未キャリブ時: ベースラインからの z スコア閾値
    eyes_closed_min_log_inc: float = 0.477  # かつ α 比が log10 でこれ以上 (=3倍) 増えていること
    eyes_closed_enter_s: float = 1.5
    eyes_closed_exit_s: float = 1.0

    # 集中 / リラックス (engagement = beta / (alpha + theta))
    eng_tau_s: float = 8.0            # 指標の平滑化時定数
    eng_lo_z: float = -0.7            # 未キャリブ時の閾値 (z スコア)
    eng_hi_z: float = 0.7
    state_dwell_s: float = 5.0        # 状態を切り替えるまでの連続時間

    # 眠気指標 (実験的): theta / (alpha + beta)
    drowsy_z: float = 2.0
    drowsy_min_log_inc: float = 0.3   # かつ θ 指標が log10 でこれ以上 (=2倍) 増えていること
    drowsy_dwell_s: float = 15.0

    # 自動ベースライン (キャリブが無い時, 最初の N 秒を安静・開眼とみなす)
    auto_baseline_s: float = 20.0
    baseline_adapt: bool = False      # True ならベースラインをその後もゆっくり追従させる
    baseline_tau_s: float = 120.0     # 追従の時定数

    # 信号品質
    flat_std_uv: float = 1.0
    ok_std_uv: float = 60.0
    noisy_std_uv: float = 150.0
    clip_uv: float = 400.0
    clip_frac: float = 0.05


@dataclass
class Calibration:
    """calibrate コマンドが作る。無ければ全部 None で自動ベースライン動作。"""
    blink_thr_uv: Optional[float] = None
    jaw_base_rms: Optional[float] = None
    jaw_ratio_thr: Optional[float] = None
    alpha_open_mean: Optional[float] = None   # log alpha ratio (TP9/TP10)
    alpha_open_std: Optional[float] = None
    alpha_closed_mean: Optional[float] = None
    eng_mean: Optional[float] = None          # log engagement (全ch平均)
    eng_std: Optional[float] = None
    eng_relax_mean: Optional[float] = None
    eng_neutral_mean: Optional[float] = None
    eng_focus_mean: Optional[float] = None
    theta_mean: Optional[float] = None
    theta_std: Optional[float] = None
    band_mean: Optional[List[float]] = None   # 20 = 4ch x 5band の log power
    band_std: Optional[List[float]] = None
    model_path: Optional[str] = None          # joblib の LDA (任意)
    created: Optional[str] = None
    notes: str = ""

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "Calibration":
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        known = {k: d.get(k) for k in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        return cls(**known)


# ----------------------------------------------------------------------------
# 部品
# ----------------------------------------------------------------------------
class OnlineSOS:
    """チャンネルごとに状態を持つ因果 SOS フィルタ。"""

    def __init__(self, sos: np.ndarray, n_ch: int):
        self.sos = sos
        self.n_ch = n_ch
        zi1 = signal.sosfilt_zi(sos)
        self.zi = np.repeat(zi1[None, :, :], n_ch, axis=0)
        self._primed = False

    def __call__(self, x: np.ndarray) -> np.ndarray:
        if x.shape[0] == 0:
            return x
        if not self._primed:
            # 初期トランジェントを減らすため最初のサンプルで状態を初期化
            self.zi = self.zi * x[0][:, None, None]
            self._primed = True
        y = np.empty_like(x)
        for c in range(self.n_ch):
            y[:, c], self.zi[c] = signal.sosfilt(self.sos, x[:, c], zi=self.zi[c])
        return y


class RingBuffer:
    def __init__(self, capacity: int, n_ch: int):
        self.buf = np.zeros((capacity, n_ch), dtype=np.float64)
        self.ts = np.zeros(capacity, dtype=np.float64)
        self.capacity = capacity
        self.n = 0  # 累積サンプル数
        self.ptr = 0

    def append(self, x: np.ndarray, ts: np.ndarray) -> None:
        k = x.shape[0]
        if k == 0:
            return
        if k >= self.capacity:
            x = x[-self.capacity:]
            ts = ts[-self.capacity:]
            k = self.capacity
        end = self.ptr + k
        if end <= self.capacity:
            self.buf[self.ptr:end] = x
            self.ts[self.ptr:end] = ts
        else:
            first = self.capacity - self.ptr
            self.buf[self.ptr:] = x[:first]
            self.ts[self.ptr:] = ts[:first]
            self.buf[: k - first] = x[first:]
            self.ts[: k - first] = ts[first:]
        self.ptr = end % self.capacity
        self.n += k

    def last(self, k: int) -> Tuple[np.ndarray, np.ndarray]:
        k = min(k, self.n, self.capacity)
        if k == 0:
            return self.buf[:0], self.ts[:0]
        idx = (np.arange(self.ptr - k, self.ptr)) % self.capacity
        return self.buf[idx], self.ts[idx]

    @property
    def filled(self) -> int:
        return min(self.n, self.capacity)


class EMA:
    """時定数 tau [s] の指数移動平均。"""

    def __init__(self, tau_s: float, dt_s: float, init: Optional[float] = None):
        self.a = 1.0 - math.exp(-dt_s / max(tau_s, 1e-6))
        self.v: Optional[float] = init

    def update(self, x: float) -> float:
        if x is None or not np.isfinite(x):
            return self.v if self.v is not None else float("nan")
        self.v = x if self.v is None else self.v + self.a * (x - self.v)
        return self.v

    @property
    def value(self) -> float:
        return float("nan") if self.v is None else self.v


class RunningMeanStd:
    """平均と標準偏差のオンライン推定 (初期は単純平均, 以降は指数忘却)。"""

    def __init__(self, tau_s: float, dt_s: float, warmup_n: int, adapt: bool = False):
        self.a = 1.0 - math.exp(-dt_s / max(tau_s, 1e-6))
        self.warmup_n = warmup_n
        self.adapt = adapt
        self.n = 0
        self.mean = 0.0
        self.var = 1.0
        self.frozen = False

    def update(self, x: float) -> None:
        if self.frozen or x is None or not np.isfinite(x):
            return
        if self.n >= self.warmup_n and not self.adapt:
            return  # ウォームアップ後は固定 (adapt=True ならゆっくり追従)
        self.n += 1
        if self.n <= self.warmup_n:
            d = x - self.mean
            self.mean += d / self.n
            if self.n > 1:
                self.var += (d * (x - self.mean) - self.var) / (self.n - 1)
        else:
            d = x - self.mean
            self.mean += self.a * d
            self.var += self.a * (d * d - self.var)

    @property
    def std(self) -> float:
        return math.sqrt(max(self.var, 1e-12))

    @property
    def ready(self) -> bool:
        return self.n >= self.warmup_n

    def z(self, x: float) -> float:
        return (x - self.mean) / self.std if self.n > 1 else 0.0


def blink_sos(fs: float) -> np.ndarray:
    """まばたき検出用フィルタ (0.3Hz 1次ハイパス + 8Hz 2次ローパス)。"""
    hp = signal.butter(1, 0.3, btype="highpass", fs=fs, output="sos")
    lp = signal.butter(2, 8.0, btype="lowpass", fs=fs, output="sos")
    return np.vstack([hp, lp])


def band_powers(x: np.ndarray, fs: float) -> np.ndarray:
    """(n, ch) -> (ch, n_bands) の線形パワー (Welch)。"""
    n = x.shape[0]
    nperseg = int(min(fs, n))
    f, p = signal.welch(x, fs=fs, nperseg=nperseg, noverlap=nperseg // 2, axis=0)
    out = np.zeros((x.shape[1], len(BANDS)))
    df = f[1] - f[0] if len(f) > 1 else 1.0
    for j, (lo, hi) in enumerate(BANDS.values()):
        m = (f >= lo) & (f < hi)
        out[:, j] = p[m].sum(axis=0) * df
    return np.maximum(out, 1e-12)


# ----------------------------------------------------------------------------
# エンジン
# ----------------------------------------------------------------------------
@dataclass
class Snapshot:
    """GUI / CLI に渡す現在の状態。"""
    t: float = 0.0
    elapsed: float = 0.0
    raw: np.ndarray = field(default_factory=lambda: np.zeros((0, 4)))
    raw_ts: np.ndarray = field(default_factory=lambda: np.zeros(0))
    quality: List[int] = field(default_factory=lambda: [2, 2, 2, 2])  # 0 good / 1 ok / 2 bad
    bands_log: np.ndarray = field(default_factory=lambda: np.full((4, 5), np.nan))
    alpha_ratio_z: float = float("nan")
    engagement: float = float("nan")      # 平滑化済み log engagement
    engagement_z: float = float("nan")
    theta_z: float = float("nan")
    state: str = "NEUTRAL"
    candidate: str = "NEUTRAL"
    candidate_progress: float = 0.0       # 0..1 (dwell の進捗)
    eyes_closed: bool = False
    jaw_active: bool = False
    drowsy: bool = False
    baseline_ready: bool = False
    baseline_progress: float = 0.0
    mode: str = "rules"                   # rules / lda
    proba: Optional[List[float]] = None   # LDA の確率 (RELAX, NEUTRAL, FOCUS)
    events: List[Tuple[float, str]] = field(default_factory=list)
    counts: Dict[str, int] = field(default_factory=dict)
    history_t: np.ndarray = field(default_factory=lambda: np.zeros(0))
    history: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))  # alpha_z, eng_z, theta_z
    thresholds: Dict[str, float] = field(default_factory=dict)


class StateEngine:
    def __init__(self, cfg: Optional[Config] = None, calib: Optional[Calibration] = None,
                 n_ch: int = 4):
        self.cfg = cfg or Config()
        self.calib = calib or Calibration()
        self.n_ch = n_ch
        fs = self.cfg.fs

        # フィルタ
        b, a = signal.iirnotch(self.cfg.notch_hz, Q=30.0, fs=fs)
        self.notch = OnlineSOS(signal.tf2sos(b, a), n_ch)
        self.bp = OnlineSOS(signal.butter(2, self.cfg.band, btype="bandpass", fs=fs, output="sos"), n_ch)
        # まばたき用: 急な 1Hz ハイパスは 300ms の山を三相波に崩すので、緩い 0.3Hz + 8Hz ローパス
        self.blink_filt = OnlineSOS(blink_sos(fs), 1)
        self.bp_emg = OnlineSOS(signal.butter(4, (20.0, 45.0), btype="bandpass", fs=fs, output="sos"), 2)

        # バッファ
        cap = int(max(self.cfg.raw_view_s, self.cfg.psd_window_s) * fs) + 1
        self.buf = RingBuffer(cap, n_ch)          # フィルタ後
        self.buf_raw = RingBuffer(cap, n_ch)      # 生 (品質判定用)
        self.buf_blink = RingBuffer(int(2 * fs), 1)
        self.buf_emg = RingBuffer(int(2 * fs), 2)

        self.hop_n = int(round(self.cfg.hop_s * fs))
        self._since_hop = 0
        self.t0: Optional[float] = None
        self.now = 0.0

        # ベースラインと指標
        dt = self.cfg.hop_s
        warm = int(self.cfg.auto_baseline_s / dt)
        mk = lambda: RunningMeanStd(self.cfg.baseline_tau_s, dt, warm, adapt=self.cfg.baseline_adapt)  # noqa: E731
        self.st_alpha = mk()
        self.st_eng = mk()
        self.st_theta = mk()
        self.st_bands = [mk() for _ in range(n_ch * len(BANDS))]
        self.st_blink_abs = mk()
        self.st_jaw_rms = mk()
        self.ema_eng = EMA(self.cfg.eng_tau_s, dt)
        self.ema_alpha = EMA(0.5, dt)
        self.ema_theta = EMA(self.cfg.eng_tau_s, dt)
        self._apply_calibration()

        # 状態機械
        self.state = "NEUTRAL"
        self.candidate = "NEUTRAL"
        self.candidate_since = 0.0
        self.eyes_closed = False
        self._ec_above_since: Optional[float] = None
        self._ec_below_since: Optional[float] = None
        self.jaw_active = False
        self._jaw_hops = 0
        self._last_jaw_t = -1e9
        self._last_blink_t = -1e9
        self._blink_times: Deque[float] = deque(maxlen=5)
        self._jaw_times: Deque[float] = deque(maxlen=5)
        self._blink_scanned = 0
        self._blink_above = False
        self._blink_t0 = 0.0
        self._blink_peak = 0.0
        self._blink_peak_t = 0.0
        self._blink_sign = 1.0
        self._last_blink_sign = 0.0
        self._last_blink_peak = 0.0
        self.drowsy = False
        self._drowsy_since: Optional[float] = None

        self.events: Deque[Tuple[float, str]] = deque(maxlen=50)
        self.n_events_total = 0                 # deque が満杯でも増え続ける通し番号
        self.event_sink = None                  # callable(t, name) を入れるとイベントごとに呼ばれる
        self.counts: Dict[str, int] = {k: 0 for k in ["blink", "double_blink", "jaw", "double_jaw", "eyes_closed"]}
        hist_n = int(self.cfg.history_s / dt)
        self.hist_t: Deque[float] = deque(maxlen=hist_n)
        self.hist: Deque[Tuple[float, float, float]] = deque(maxlen=hist_n)
        self.quality = [2] * n_ch
        self.bands_log = np.full((n_ch, len(BANDS)), np.nan)
        self.proba: Optional[np.ndarray] = None
        self.ema_proba: Optional[np.ndarray] = None
        self.model = None
        if self.calib.model_path:
            self._load_model(self.calib.model_path)

    # ------------------------------------------------------------------
    def _apply_calibration(self) -> None:
        c = self.calib

        def freeze(st: RunningMeanStd, mean: Optional[float], std: Optional[float]) -> None:
            if mean is not None:
                st.mean = float(mean)
                st.var = float(std) ** 2 if std else st.var
                st.n = st.warmup_n
                st.frozen = True

        freeze(self.st_alpha, c.alpha_open_mean, c.alpha_open_std)
        freeze(self.st_eng, c.eng_mean, c.eng_std)
        freeze(self.st_theta, c.theta_mean, c.theta_std)
        if c.jaw_base_rms:
            freeze(self.st_jaw_rms, c.jaw_base_rms, None)
        if c.band_mean and c.band_std:
            for st, m, s in zip(self.st_bands, c.band_mean, c.band_std):
                freeze(st, m, s)

    def _load_model(self, path: str) -> None:
        try:
            import joblib  # noqa: WPS433
            self.model = joblib.load(path)
        except Exception as e:  # pragma: no cover - 任意機能
            self.model = None
            self._log_event("model_load_failed:%s" % type(e).__name__)

    def reset_baseline(self) -> None:
        """自動ベースラインを取り直す (r キー)。キャリブ済みの値は保持。"""
        for st in [self.st_alpha, self.st_eng, self.st_theta, self.st_blink_abs, self.st_jaw_rms, *self.st_bands]:
            if not st.frozen:
                st.n = 0
                st.mean = 0.0
                st.var = 1.0

    # ------------------------------------------------------------------
    def process(self, x: np.ndarray, ts: Optional[np.ndarray] = None) -> None:
        """チャンクを投入。x: (n, n_ch)。"""
        x = np.asarray(x, dtype=np.float64)
        if x.ndim != 2 or x.shape[0] == 0:
            return
        if x.shape[1] > self.n_ch:
            x = x[:, : self.n_ch]
        n = x.shape[0]
        if ts is None:
            t_end = time.time()
            ts = t_end - (n - 1 - np.arange(n)) / self.cfg.fs
        ts = np.asarray(ts, dtype=np.float64)
        if self.t0 is None:
            self.t0 = float(ts[0])
        self.now = float(ts[-1])

        xn = self.notch(x)
        y = self.bp(xn)
        self.buf_raw.append(x, ts)
        self.buf.append(y, ts)
        self.buf_blink.append(self.blink_filt(xn[:, FRONTAL].mean(axis=1, keepdims=True)), ts)
        self.buf_emg.append(self.bp_emg(y[:, TEMPORAL]), ts)

        # まばたきはサンプル単位で見る (ホップ待ちだとピークを取り逃す)
        self._scan_blinks()

        self._since_hop += n
        while self._since_hop >= self.hop_n:
            self._since_hop -= self.hop_n
            self._hop()

    # ------------------------------------------------------------------
    def _scan_blinks(self) -> None:
        """額の低周波信号を 1 サンプルずつ見て、閾値を上抜け→下抜けした山を 1 回のまばたきとする。"""
        k = self.buf_blink.n - self._blink_scanned
        if k <= 0:
            return
        f, ts = self.buf_blink.last(k)
        self._blink_scanned = self.buf_blink.n
        if f.shape[0] == 0:
            return
        fs_ = f[:, 0]
        base = self.st_blink_abs.mean if self.st_blink_abs.n > 5 else 20.0
        thr = self.calib.blink_thr_uv or max(self.cfg.blink_min_uv, self.cfg.blink_k * base)
        cfg = self.cfg
        for sv, t in zip(fs_, ts):
            v = abs(float(sv))
            if not self._blink_above:
                if v > thr:
                    self._blink_above = True
                    self._blink_t0 = float(t)
                    self._blink_peak = v
                    self._blink_peak_t = float(t)
                    self._blink_sign = 1.0 if sv > 0 else -1.0
            else:
                if v > self._blink_peak:
                    self._blink_peak, self._blink_peak_t = v, float(t)
                if v < thr * 0.7:
                    self._blink_above = False
                    dur = float(t) - self._blink_t0
                    t_peak = self._blink_peak_t
                    # ハイパス後のアンダーシュート (逆符号で小さい山) は数えない
                    undershoot = (t_peak - self._last_blink_t < 0.6 and self._blink_sign != self._last_blink_sign
                                  and self._blink_peak < 0.7 * self._last_blink_peak)
                    if 0.03 <= dur <= 0.8 and not self.jaw_active and not undershoot \
                            and t_peak - self._last_blink_t >= cfg.blink_refractory_s:
                        self._last_blink_t = t_peak
                        self._last_blink_sign = self._blink_sign
                        self._last_blink_peak = self._blink_peak
                        self._blink_times.append(t_peak)
                        self._emit("blink", t_peak)
                        if len(self._blink_times) >= 2 \
                                and t_peak - self._blink_times[-2] <= cfg.double_blink_window_s:
                            self._emit("double_blink", t_peak)
                            self._blink_times.clear()

    # ------------------------------------------------------------------
    def _hop(self) -> None:
        cfg = self.cfg
        fs = cfg.fs
        t = self.now
        self._update_quality()
        good = [q < 2 for q in self.quality]

        # --- 噛みしめ (EMG RMS) ---
        emg, _ = self.buf_emg.last(int(0.25 * fs))
        rms = float(np.sqrt(np.mean(emg ** 2))) if emg.shape[0] > 0 else 0.0
        base_rms = self.calib.jaw_base_rms or (self.st_jaw_rms.mean if self.st_jaw_rms.n > 10 else max(rms, 1e-6))
        jaw_ratio = rms / max(base_rms, 1e-6)
        jaw_thr = self.calib.jaw_ratio_thr or cfg.jaw_k
        if jaw_ratio > jaw_thr:
            self._jaw_hops += 1
        else:
            self._jaw_hops = 0
        was_active = self.jaw_active
        self.jaw_active = self._jaw_hops >= cfg.jaw_min_hops
        if self.jaw_active and not was_active and t - self._last_jaw_t >= cfg.jaw_refractory_s:
            self._last_jaw_t = t
            self._jaw_times.append(t)
            self._emit("jaw", t)
            if len(self._jaw_times) >= 2 and t - self._jaw_times[-2] <= cfg.double_jaw_window_s:
                self._emit("double_jaw", t)
                self._jaw_times.clear()
        if not self.jaw_active and jaw_ratio < 2.0:
            self.st_jaw_rms.update(rms)

        # --- 帯域パワー ---
        win, _ = self.buf.last(int(cfg.psd_window_s * fs))
        if win.shape[0] < int(0.5 * fs):
            return
        bp = band_powers(win, fs)
        self.bands_log = np.log10(bp)
        th, al, be = bp[:, 1], bp[:, 2], bp[:, 3]
        alpha_ratio = np.log10(al / (th + be))
        engagement = np.log10(be / (al + th))
        theta_idx = np.log10(th / (al + be))
        temporal_ok = [i for i in TEMPORAL if good[i]] or TEMPORAL
        all_ok = [i for i in range(self.n_ch) if good[i]] or list(range(self.n_ch))
        ar = float(np.mean(alpha_ratio[temporal_ok]))
        eng = float(np.mean(engagement[all_ok]))
        thi = float(np.mean(theta_idx[all_ok]))

        # --- ベースライン更新 (アーチファクト中は止める) ---
        artifact = self.jaw_active or (t - self._last_blink_t < 0.5)
        clean = (not artifact) and any(good)
        if clean and not self.eyes_closed:
            self.st_alpha.update(ar)
            self.st_eng.update(eng)
            self.st_theta.update(thi)
            for st, v in zip(self.st_bands, self.bands_log.ravel()):
                st.update(float(v))
        if clean:
            fb, _ = self.buf_blink.last(int(cfg.hop_s * fs))
            if fb.shape[0]:
                self.st_blink_abs.update(float(np.mean(np.abs(fb))))

        # --- α比の平滑化 (アーチファクト中は値を保持して汚さない) ---
        ar_s = self.ema_alpha.update(ar) if not artifact else self.ema_alpha.value
        ar_z = self.st_alpha.z(ar_s)

        # --- 目閉じ ---
        c = self.calib
        if c.alpha_open_mean is not None and c.alpha_closed_mean is not None:
            mid = 0.5 * (c.alpha_open_mean + c.alpha_closed_mean)
            margin = 0.25 * abs(c.alpha_closed_mean - c.alpha_open_mean)
            ec_on = ar_s > mid
            ec_off = ar_s < mid - margin
        else:
            inc = ar_s - self.st_alpha.mean
            ec_on = ar_z > cfg.eyes_closed_z and inc > cfg.eyes_closed_min_log_inc
            ec_off = ar_z < cfg.eyes_closed_z * 0.5 or inc < cfg.eyes_closed_min_log_inc * 0.5
        if not self.eyes_closed:
            if ec_on and self.st_alpha.ready:
                self._ec_above_since = self._ec_above_since or t
                if t - self._ec_above_since >= cfg.eyes_closed_enter_s:
                    self.eyes_closed = True
                    self._ec_below_since = None
                    self._emit("eyes_closed", t)
            else:
                self._ec_above_since = None
        else:
            if ec_off:
                self._ec_below_since = self._ec_below_since or t
                if t - self._ec_below_since >= cfg.eyes_closed_exit_s:
                    self.eyes_closed = False
                    self._ec_above_since = None
                    self._emit("eyes_open", t)
            else:
                self._ec_below_since = None

        # --- 集中度・θ の平滑化 (目を閉じている間は α が支配的になり集中度が意味を失うので凍結) ---
        hold = artifact or self.eyes_closed or (ec_on and self.st_alpha.ready)
        if not hold:
            eng_s = self.ema_eng.update(eng)
            thi_s = self.ema_theta.update(thi)
        else:
            eng_s, thi_s = self.ema_eng.value, self.ema_theta.value
        eng_z = self.st_eng.z(eng_s)
        thi_z = self.st_theta.z(thi_s)

        # --- 集中 / リラックス ---
        if self.model is not None and all(st.n > 1 for st in self.st_bands):
            feats = np.array([st.z(float(v)) for st, v in zip(self.st_bands, self.bands_log.ravel())])[None, :]
            try:
                p = self.model.predict_proba(feats)[0]
                order = [list(self.model.classes_).index(s) for s in STATES]
                p = p[order]
                if not hold or self.ema_proba is None:
                    self.ema_proba = p if self.ema_proba is None else self.ema_proba + (cfg.hop_s / 5.0) * (p - self.ema_proba)
                self.proba = self.ema_proba
                cand = STATES[int(np.argmax(self.ema_proba))]
                mode = "lda"
            except Exception:
                cand, mode = self._rule_candidate(eng_s, eng_z), "rules"
        else:
            cand, mode = self._rule_candidate(eng_s, eng_z), "rules"
        self.mode = mode
        if hold or not any(good):
            cand = self.state  # 目閉じ・アーチファクト・全ch不良のときは状態を動かさない
        if cand != self.candidate:
            self.candidate = cand
            self.candidate_since = t
        dwell = cfg.state_dwell_s if mode == "rules" else 3.0
        if self.candidate != self.state and t - self.candidate_since >= dwell:
            self.state = self.candidate
            self._emit("state:%s" % self.state, t)
        self.candidate_progress = 0.0 if self.candidate == self.state else min(1.0, (t - self.candidate_since) / dwell)

        # --- 眠気 (実験的) ---
        if thi_z > cfg.drowsy_z and (thi_s - self.st_theta.mean) > cfg.drowsy_min_log_inc \
                and self.st_theta.ready and not self.eyes_closed:
            self._drowsy_since = self._drowsy_since or t
            if not self.drowsy and t - self._drowsy_since >= cfg.drowsy_dwell_s:
                self.drowsy = True
                self._emit("drowsy", t)
        else:
            self._drowsy_since = None
            self.drowsy = False

        self.alpha_ratio_z, self.engagement_z, self.theta_z = ar_z, eng_z, thi_z
        self.engagement = eng_s
        self.hist_t.append(t)
        self.hist.append((ar_z, eng_z, thi_z))

    def _rule_candidate(self, eng_s: float, eng_z: float) -> str:
        c, cfg = self.calib, self.cfg
        if c.eng_relax_mean is not None and c.eng_focus_mean is not None and c.eng_focus_mean > c.eng_relax_mean:
            if c.eng_neutral_mean is not None and c.eng_relax_mean < c.eng_neutral_mean < c.eng_focus_mean:
                lo = 0.5 * (c.eng_relax_mean + c.eng_neutral_mean)   # 中立の実測を中心にする
                hi = 0.5 * (c.eng_neutral_mean + c.eng_focus_mean)
            else:
                span = c.eng_focus_mean - c.eng_relax_mean
                lo = c.eng_relax_mean + 0.33 * span
                hi = c.eng_relax_mean + 0.67 * span
            if eng_s > hi:
                return "FOCUS"
            if eng_s < lo:
                return "RELAX"
            return "NEUTRAL"
        if not self.st_eng.ready:
            return "NEUTRAL"
        if eng_z > cfg.eng_hi_z:
            return "FOCUS"
        if eng_z < cfg.eng_lo_z:
            return "RELAX"
        return "NEUTRAL"

    # ------------------------------------------------------------------
    def _update_quality(self) -> None:
        cfg = self.cfg
        y, _ = self.buf.last(int(cfg.fs))
        r, _ = self.buf_raw.last(int(cfg.fs))
        if y.shape[0] < int(0.5 * cfg.fs):
            self.quality = [2] * self.n_ch
            return
        q = []
        for c in range(self.n_ch):
            sd = float(np.std(y[:, c]))
            raw_sd = float(np.std(r[:, c]))
            clip = float(np.mean(np.abs(y[:, c]) > cfg.clip_uv))
            if raw_sd < 0.1 or sd < cfg.flat_std_uv:
                q.append(2)      # フラット = 電極が浮いてる / 切断
            elif sd > cfg.noisy_std_uv or clip > cfg.clip_frac:
                q.append(2)      # 暴れてる = 接触不良
            elif sd > cfg.ok_std_uv:
                q.append(1)
            else:
                q.append(0)
        self.quality = q

    def _emit(self, name: str, t: float) -> None:
        self.events.append((t, name))
        self.n_events_total += 1
        base = name.split(":")[0]
        if base in self.counts:
            self.counts[base] += 1
        if self.event_sink is not None:
            try:
                self.event_sink(t, name)
            except Exception:
                pass

    def _log_event(self, name: str) -> None:
        self._emit(name, self.now)

    # ------------------------------------------------------------------
    def snapshot(self) -> Snapshot:
        raw, ts = self.buf.last(int(self.cfg.raw_view_s * self.cfg.fs))
        hist = np.array(self.hist) if self.hist else np.zeros((0, 3))
        t0 = self.now if self.t0 is None else self.t0
        thr = {
            "eng_lo": self.cfg.eng_lo_z, "eng_hi": self.cfg.eng_hi_z,
            "ec": self.cfg.eyes_closed_z, "drowsy": self.cfg.drowsy_z,
        }
        return Snapshot(
            t=self.now, elapsed=self.now - t0,
            raw=raw, raw_ts=ts - self.now,
            quality=list(self.quality), bands_log=self.bands_log.copy(),
            alpha_ratio_z=getattr(self, "alpha_ratio_z", float("nan")),
            engagement=getattr(self, "engagement", float("nan")),
            engagement_z=getattr(self, "engagement_z", float("nan")),
            theta_z=getattr(self, "theta_z", float("nan")),
            state=self.state, candidate=self.candidate,
            candidate_progress=getattr(self, "candidate_progress", 0.0),
            eyes_closed=self.eyes_closed, jaw_active=self.jaw_active, drowsy=self.drowsy,
            baseline_ready=self.st_eng.ready,
            baseline_progress=min(1.0, self.st_eng.n / max(self.st_eng.warmup_n, 1)),
            mode=getattr(self, "mode", "rules"),
            proba=None if self.proba is None else [float(v) for v in self.proba],
            events=[(t - t0, n) for t, n in list(self.events)[-12:]],
            counts=dict(self.counts),
            history_t=np.array(self.hist_t) - self.now if self.hist_t else np.zeros(0),
            history=hist, thresholds=thr,
        )
