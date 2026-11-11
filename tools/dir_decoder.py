"""direction_cues.py の録音で学習し、いまの脳波から 前/後ろ/左/右/休み を当てる (gyro_look.py から使う)。

手がかりは脳波の帯域の強さだけ (耳と額の 4 電極 × θ α β = 12 個)。録音のときと同じ作り方で、
直近 2.5 秒から 0.5 秒ごとに当てる。当たる率は録音のときで 5 択 約 30% (でたらめなら 20%) なので、
「操作に反映できるか」の確認用。噛みしめ中・頭を振っている間は当てない。

  python tools/dir_decoder.py data/dir_20261111_1455_sato # 学習して、ブロックをまたいだ正解率だけ出す
"""
from __future__ import annotations

import sys
import warnings
from collections import deque
from pathlib import Path

import numpy as np
from scipy import signal

sys.path.insert(0, str(Path(__file__).resolve().parent))
import direction_analyze as da  # noqa: E402

warnings.filterwarnings("ignore", category=UserWarning)
KEYCODE = {"前": 13, "後ろ": 1, "左": 0, "右": 2}     # macOS の仮想キーコード W S A D
KEYNAME = {"前": "W", "後ろ": "S", "左": "A", "右": "D"}


def train(prefix: str):
    """録音から学習する。戻り値: (学習済みモデル, クラス名, ブロックをまたいだ正解率)"""
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    t, x, gyro, ev = da.load(prefix)
    fs, eeg, emg, eog = da.preprocess(t, x)
    F, y, g, flags, _, _ = da.epochs(t, fs, eeg, emg, eog, gyro, ev)
    r = da.evaluate(F["eeg"], y, g, n_perm=0)
    clf = make_pipeline(StandardScaler(), LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"))
    clf.fit(F["eeg"], y)
    return clf, list(clf.classes_), (r[0] if r else float("nan")), fs


def features(win: np.ndarray, fs: float) -> np.ndarray:
    """録音の解析 (direction_analyze.epochs) と同じ特徴: 2.5 秒の θ α β の log 平均パワー × 4 電極。
    win は直近 4 秒ほどの生データ (n, 4)。端の影響を避けるため長めに取ってフィルタし、最後の 2.5 秒を使う。"""
    n = signal.tf2sos(*signal.iirnotch(50.0, 30.0, fs=fs))
    xn = signal.sosfiltfilt(n, win - np.median(win, axis=0), axis=0)
    e = signal.sosfiltfilt(signal.butter(4, (1, 45), btype="bandpass", fs=fs, output="sos"), xn, axis=0)
    seg = e[-int(fs * (da.WIN[1] - da.WIN[0])):]
    f, p = signal.welch(seg, fs=fs, nperseg=min(256, len(seg)), axis=0)
    return np.concatenate([np.log10(p[(f >= lo) & (f < hi)].mean(axis=0) + 1e-12) for lo, hi in da.BANDS.values()])


class LiveDirDecoder:
    def __init__(self, prefix: str):
        self.clf, classes, self.cv_acc, self.fs = train(prefix)
        self.classes = [str(c) for c in classes]
        self.fs = 256.0
        self.buf = deque(maxlen=int(self.fs * 4))
        self.probs = deque(maxlen=3)          # 直近 3 回 (1.5 秒) の確率を平均してから決める
        self.choice = "休み"
        self.p = 0.0
        self.last = {}
        self._t = 0.0
        self.paused = False

    def push(self, x: np.ndarray, now: float, blocked: bool) -> bool:
        """生データを足し、0.5 秒ごとに当て直す。選んだ方向が変わったら True。"""
        self.buf.extend(x)
        if now - self._t < 0.5 or len(self.buf) < self.buf.maxlen:
            return False
        self._t = now
        self.paused = blocked
        if blocked:
            return False
        pr = self.clf.predict_proba(features(np.array(self.buf), self.fs)[None, :])[0]
        self.probs.append(pr)
        m = np.mean(np.array(self.probs), axis=0)
        self.last = {str(c): round(float(v), 2) for c, v in zip(self.classes, m)}
        k = int(np.argmax(m))
        new = self.classes[k] if m[k] > 1.0 / len(self.classes) + 0.08 else "休み"   # 自信が低いときは止まる
        self.p = float(m[k])
        changed = new != self.choice
        self.choice = new
        return changed


if __name__ == "__main__":
    clf, classes, acc, fs = train(sys.argv[1])
    print("学習: クラス %s、ブロックをまたいだ正解率 %.1f%% (でたらめ %.1f%%)" % (classes, 100 * acc, 100 / len(classes)))
