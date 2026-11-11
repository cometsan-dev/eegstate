"""偽の Muse を LSL に流す (EEG 5ch 256 Hz + ACC/GYRO 52 Hz)。実機なしで extras_view を試す用。

  python tools/fake_muse_lsl.py --name FakeMuse --seconds 100

台本 (開始からの秒): 18 噛みしめ左 / 22 噛みしめ右 / 26 眉上げ / 30 まばたき / 33 左ウインク / 36 右ウインク / 50 二回まばたき /
  40-48 目閉じ / 52 うなずき / 56 首振り / 60-64 首かしげ(右に傾けたまま) /
  66- 視線較正に合わせて 70-73 左, 76-79 右 (声の 1 秒後に動く) / 84 視線左 / 88 視線右

--scenario look (tools/gyro_look.py の試験用, 30 秒ごとに繰り返し。ジャイロ z = 左右, y = 上下):
  5 右へさっと 20° → 6 ゆっくり戻す (12 度/秒) / 9 左へさっと 30° → 10 ゆっくり戻す /
  14 上へさっと 15° → 15 ゆっくり戻す / 18-20 18 度/秒でゆっくり右へ (下限 20 より遅い) /
  22 右へ大きく 60° (0.5 秒) → 23 ゆっくり戻す
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import pylsl
from scipy import signal

FS = 256
FS_IMU = 52


def outlet(name, typ, n, rate, labels, fmt="float32"):
    info = pylsl.StreamInfo(name, typ, n, rate, fmt, "%s-%s" % (name, typ))
    ch = info.desc().append_child("channels")
    for l in labels:
        ch.append_child("channel").append_child_value("label", l)
    return pylsl.StreamOutlet(info)


LOOK_PERIOD = 30.0
# (開始秒, 軸, 角度, 秒, 形)  形: "flick" = 速い振り (半波の正弦), "slow" = 一定の速さ
LOOK_SCRIPT = [
    (5.0, 2, 20, 0.25, "flick"), (6.0, 2, -20, 20 / 12, "slow"),
    (9.0, 2, -30, 0.30, "flick"), (10.0, 2, 30, 30 / 12, "slow"),
    (14.0, 1, 15, 0.25, "flick"), (15.0, 1, -15, 15 / 12, "slow"),
    (18.0, 2, 36, 2.0, "slow"),
    (22.0, 2, 60, 0.50, "flick"), (23.0, 2, -60, 60 / 12, "slow"),
]


def look_gyro(t: np.ndarray) -> np.ndarray:
    """振り向きの台本どおりの角速度 (度/秒)。"""
    out = np.zeros((len(t), 3))
    u = t % LOOK_PERIOD
    for t_on, ax, deg, dur, kind in LOOK_SCRIPT:
        m = (u >= t_on) & (u < t_on + dur)
        if kind == "flick":
            out[m, ax] += deg * np.pi / (2 * dur) * np.sin(np.pi * (u[m] - t_on) / dur)
        else:
            out[m, ax] += deg / dur
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="FakeMuse")
    ap.add_argument("--seconds", type=float, default=100)
    ap.add_argument("--scenario", choices=["gestures", "look"], default="gestures")
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    o_eeg = outlet(a.name, "EEG", 5, FS, ["TP9", "AF7", "AF8", "TP10", "Right AUX"])
    o_acc = outlet(a.name, "ACC", 3, FS_IMU, ["X", "Y", "Z"])
    o_gyr = outlet(a.name, "GYRO", 3, FS_IMU, ["X", "Y", "Z"])
    sos_pink = signal.butter(1, 3, btype="lowpass", fs=FS, output="sos")
    sos_emg = signal.butter(4, (20, 100), btype="bandpass", fs=FS, output="sos")
    zi_p = [signal.sosfilt_zi(sos_pink) * 0 for _ in range(5)]
    zi_e = [signal.sosfilt_zi(sos_emg) * 0 for _ in range(5)]
    t0 = time.time(); n_eeg = 0; n_imu = 0
    while time.time() - t0 < a.seconds:
        el = time.time() - t0
        # ---- EEG ----
        due = int(el * FS) - n_eeg
        if due > 0:
            t = (n_eeg + np.arange(due)) / FS
            x = np.zeros((due, 5))
            for c in range(5):
                w, zi_p[c] = signal.sosfilt(sos_pink, rng.standard_normal(due) * 40, zi=zi_p[c])
                x[:, c] = w + rng.standard_normal(due) * 2.0
            closed = (40 <= t) & (t < 48)
            alpha = np.sin(2 * np.pi * 10 * t)
            x[:, 0] += alpha * np.where(closed, 25, 6); x[:, 3] += alpha * np.where(closed, 25, 6)
            x[:, 1] += alpha * 3; x[:, 2] += alpha * 3
            x[:, :4] += 5 * np.sin(2 * np.pi * 50 * t)[:, None]
            emg_gain = np.zeros((due, 5)) + 0.03

            def win(t_on, dur):
                return (t >= t_on) & (t < t_on + dur)
            emg_gain[win(18, 0.8), 0] = 1.0; emg_gain[win(18, 0.8), 3] = 0.15
            emg_gain[win(22, 0.8), 3] = 1.0; emg_gain[win(22, 0.8), 0] = 0.15
            emg_gain[win(26, 0.8), 1] = 0.8; emg_gain[win(26, 0.8), 2] = 0.8
            for c in range(5):
                e, zi_e[c] = signal.sosfilt(sos_emg, rng.standard_normal(due) * 60, zi=zi_e[c])
                x[:, c] += e * emg_gain[:, c]

            def bump(t_on, amp7, amp8):
                u = (t - t_on) / 0.3; m = (u >= 0) & (u <= 1)
                pulse = np.zeros(due); pulse[m] = np.sin(np.pi * u[m]) ** 2
                x[:, 1] += amp7 * pulse; x[:, 2] += amp8 * pulse
            bump(30, 220, 200); bump(33, 220, 40); bump(36, 40, 220)
            bump(50.0, 210, 200); bump(50.45, 210, 200)   # 二回まばたき
            # 視線: 左 = AF7 +60 / AF8 −60, 右 = 逆 (ゆっくり立ち上がる)
            for lo, hi, s in ((70, 73, -1), (76, 79, +1), (84, 86, -1), (88, 90, +1)):
                m = (t >= lo) & (t < hi)
                x[m, 1] += -s * 60; x[m, 2] += s * 60
            o_eeg.push_chunk(x.astype(np.float32).tolist(), (t0 + t).tolist())
            n_eeg += due
        # ---- IMU ----
        due = int(el * FS_IMU) - n_imu
        if due > 0:
            t = (n_imu + np.arange(due)) / FS_IMU
            gyr = rng.standard_normal((due, 3)) * 1.5 + np.array([-2.0, -2.6, -2.1])
            acc = np.tile([-0.26, -0.07, 0.96], (due, 1)) + rng.standard_normal((due, 3)) * 0.004
            if a.scenario == "look":
                gyr += look_gyro(t)
            else:
                for t_on, ax in ((52, 1), (56, 2), (60, 0)):
                    m = (t >= t_on) & (t < t_on + 1.5)
                    gyr[m, ax] += 110 * np.sin(2 * np.pi * 2 * (t[m] - t_on))
            hold = (t >= 61.5) & (t < 64) & (a.scenario == "gestures")
            ang = np.radians(20)
            acc[hold] = np.array([-0.26, np.sin(ang) * 0.96, np.cos(ang) * 0.96])
            o_acc.push_chunk(acc.astype(np.float32).tolist(), (t0 + t).tolist())
            o_gyr.push_chunk(gyr.astype(np.float32).tolist(), (t0 + t).tolist())
            n_imu += due
        time.sleep(0.01)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
