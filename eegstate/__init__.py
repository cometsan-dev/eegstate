"""eegstate — Muse 2016 (MU-02) 向けリアルタイム脳波状態モニタ。

入力: LSL (BlueMuse / muselsl) / 録音CSV再生 / シミュレータ
出力: 生波形・帯域パワー・指標・状態 (RELAX / NEUTRAL / FOCUS, 目閉じ, 噛みしめ, まばたき)
"""

__version__ = "0.1.0"

from .processing import Config, Calibration, StateEngine, CHANNELS, BANDS  # noqa: F401
