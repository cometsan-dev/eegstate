"""周波数ビューア: スペクトル + スペクトログラム + α ピーク (PyQt6 + pyqtgraph)。

eegstate のエンジンとは独立に LSL を読むだけ (検出ロジックには触れない)。

  python tools/spectrum_view.py                 # Muse (LSL)
  python tools/spectrum_view.py --source sim    # シミュレータ

キー: 0 耳2chの平均 / 1-4 TP9 AF7 AF8 TP10 / 5 4chの平均 (スペクトログラムの対象)
      n 50Hz ノッチ切替 / l 縦軸 log ⇔ 直線 / z 拡大を戻す / f 全画面 / q 終了
マウス: ホイールで拡大縮小, ドラッグで移動
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pyqtgraph as pg
from PyQt6 import QtCore, QtWidgets
from scipy import signal

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from eegstate.processing import CHANNELS  # noqa: E402
from eegstate.sources import make_source  # noqa: E402

CH_COLORS = ["#60a5fa", "#f472b6", "#fb923c", "#34d399"]
BANDS = [("δ デルタ", 1, 4, "#64748b"), ("θ シータ", 4, 8, "#22d3ee"), ("α アルファ", 8, 13, "#a78bfa"),
         ("β ベータ", 13, 30, "#f59e0b"), ("γ ガンマ", 30, 45, "#ef4444")]
SPEC_SRC = {"0": ("耳 2ch 平均 (TP9+TP10)", [0, 3]), "1": ("TP9", [0]), "2": ("AF7", [1]),
            "3": ("AF8", [2]), "4": ("TP10", [3]), "5": ("4ch 平均", [0, 1, 2, 3])}


class SpectrumView(QtWidgets.QMainWindow):
    def __init__(self, src, notch_hz: float = 50.0, history_s: float = 40.0):
        super().__init__()
        self.src = src
        self.fs = src.fs
        self.notch_on = True
        self.log_y = True
        self.spec_key = "0"
        self.notch_hz = notch_hz
        self.win = int(2 * self.fs)                     # PSD の窓 2 s → 0.5 Hz 刻み
        self.buf = np.zeros((0, 4))
        self.hop_ms = 250
        self.n_cols = int(history_s * 1000 / self.hop_ms)
        self.f = np.fft.rfftfreq(self.win, 1 / self.fs)
        self.fmax_spec = 45.0
        self.nf_spec = int(np.searchsorted(self.f, self.fmax_spec)) + 1
        self.img = np.full((self.n_cols, self.nf_spec), np.nan)
        self.sos_hp = signal.butter(2, 0.5, btype="highpass", fs=self.fs, output="sos")
        b, a = signal.iirnotch(notch_hz, 30.0, fs=self.fs)
        self.sos_notch = signal.tf2sos(b, a)
        self.setWindowTitle("eegstate — 周波数ビューア")
        self.resize(1300, 860)
        pg.setConfigOptions(antialias=True, background="#0f1115", foreground="#d1d5db")
        self._build()
        t = QtCore.QTimer(self); t.timeout.connect(self._pump); t.start(20)
        u = QtCore.QTimer(self); u.timeout.connect(self._update); u.start(self.hop_ms)
        self._timers = (t, u)

    # ------------------------------------------------------------------
    def _build(self) -> None:
        w = QtWidgets.QWidget(); self.setCentralWidget(w)
        w.setStyleSheet("background:#0f1115; color:#e5e7eb;")
        v = QtWidgets.QVBoxLayout(w); v.setContentsMargins(6, 6, 6, 6)
        self.lbl = QtWidgets.QLabel("")
        self.lbl.setStyleSheet("color:#e5e7eb; font-size:15px; padding:4px;")
        v.addWidget(self.lbl)
        glw = pg.GraphicsLayoutWidget(); v.addWidget(glw, stretch=1)

        # --- スペクトル ---
        p = glw.addPlot(row=0, col=0)
        p.setTitle("パワースペクトル (直近 2 秒)  ■TP9 ■AF7 ■AF8 ■TP10")
        p.setLabel("bottom", "周波数", units="Hz"); p.setLabel("left", "パワー log10(µV²/Hz)")
        p.showGrid(x=True, y=True, alpha=0.15)
        p.addLegend(offset=(-10, 5))
        for name, lo, hi, col in BANDS:
            c = pg.mkColor(col); c.setAlpha(28)
            p.addItem(pg.LinearRegionItem(values=(lo, hi), movable=False, brush=c, pen=pg.mkPen(None)))
            t = pg.TextItem(name, color=col, anchor=(0.5, 0)); p.addItem(t, ignoreBounds=True); t.setPos((lo + hi) / 2, 0)
            setattr(self, "_bandlbl_%d" % lo, t)
        self.band_labels = [getattr(self, "_bandlbl_%d" % lo) for _, lo, _, _ in BANDS]
        self.line_notch = pg.InfiniteLine(pos=self.notch_hz, angle=90,
                                          pen=pg.mkPen("#6b7280", style=QtCore.Qt.PenStyle.DotLine),
                                          label="電源 %.0fHz" % self.notch_hz,
                                          labelOpts={"position": 0.9, "color": "#9ca3af"})
        p.addItem(self.line_notch, ignoreBounds=True)
        self.curves = [p.plot(pen=pg.mkPen(CH_COLORS[i], width=2), name=CHANNELS[i]) for i in range(4)]
        self.peak_marks = pg.ScatterPlotItem(size=9, pen=pg.mkPen("#ffffff"), brush=pg.mkBrush("#ffffff"))
        p.addItem(self.peak_marks)
        self.p_spec = p

        # --- スペクトログラム ---
        q = glw.addPlot(row=1, col=0)
        q.setLabel("bottom", "秒 (0 = 今)"); q.setLabel("left", "周波数", units="Hz")
        self.img_item = pg.ImageItem(axisOrder="row-major")
        q.addItem(self.img_item)
        cmap = pg.colormap.get("inferno")
        self.img_item.setLookupTable(cmap.getLookupTable(nPts=256))
        hist_s = self.n_cols * self.hop_ms / 1000
        df = self.f[1] - self.f[0]
        self.img_rect = QtCore.QRectF(-hist_s, -df / 2, hist_s, self.nf_spec * df)
        for name, lo, hi, col in BANDS[1:4]:
            q.addItem(pg.InfiniteLine(pos=lo, angle=0, pen=pg.mkPen(col, width=1, style=QtCore.Qt.PenStyle.DashLine)))
        q.setYRange(0, self.fmax_spec); q.setXRange(-hist_s, 0)
        self.p_sg = q
        glw.ci.layout.setRowStretchFactor(0, 3); glw.ci.layout.setRowStretchFactor(1, 2)

        help_lbl = QtWidgets.QLabel(
            "スペクトログラムの対象  0:耳2ch平均  1:TP9  2:AF7  3:AF8  4:TP10  5:4ch平均   "
            "n:50Hzノッチ切替  l:縦軸 log/直線  z:拡大を戻す  f:全画面  q:終了   ホイール:拡大縮小  ドラッグ:移動")
        help_lbl.setStyleSheet("color:#9ca3af; font-size:11px;")
        v.addWidget(help_lbl)
        self._reset_zoom()

    def _reset_zoom(self) -> None:
        self.p_spec.setXRange(0, 60)
        self.p_spec.enableAutoRange(axis="y", enable=True)
        hist_s = self.n_cols * self.hop_ms / 1000
        self.p_sg.setXRange(-hist_s, 0); self.p_sg.setYRange(0, self.fmax_spec)

    # ------------------------------------------------------------------
    def _pump(self) -> None:
        c = self.src.read()
        if c is None:
            return
        self.buf = np.vstack([self.buf, c[0]])[-int(self.fs * 6):]

    def _psd(self) -> np.ndarray:
        x = self.buf[-int(self.fs * 4):]
        x = signal.sosfiltfilt(self.sos_hp, x, axis=0)
        if self.notch_on:
            x = signal.sosfiltfilt(self.sos_notch, x, axis=0)
        x = x[-self.win:]
        win = signal.get_window("hann", self.win)
        X = np.fft.rfft((x - x.mean(axis=0)) * win[:, None], axis=0)
        return (np.abs(X) ** 2) / (self.fs * (win ** 2).sum()) * 2   # µV²/Hz (片側)

    def _update(self) -> None:
        if self.buf.shape[0] < self.fs * 4:
            self.lbl.setText("データ待ち… (%d / %d サンプル)" % (self.buf.shape[0], int(self.fs * 4)))
            return
        P = self._psd()                                   # (nf, 4)
        sel = (self.f >= 0.5) & (self.f <= self.fs / 2)
        for i, c in enumerate(self.curves):
            y = np.log10(P[sel, i] + 1e-6) if self.log_y else P[sel, i]
            c.setData(self.f[sel], y)
        # α ピーク (7〜13 Hz の最大)。耳の 2ch を主に見る
        am = (self.f >= 7) & (self.f <= 13)
        peaks, txt = [], []
        for i in range(4):
            k = int(np.argmax(P[am, i])); fpk = float(self.f[am][k])
            # ピークらしさ: 両側 (5-7, 13-15 Hz) との比
            side = np.r_[P[(self.f >= 5) & (self.f < 7), i], P[(self.f > 13) & (self.f <= 15), i]].mean()
            ratio = float(P[am, i][k] / (side + 1e-9))
            peaks.append((fpk, np.log10(P[am, i][k] + 1e-6) if self.log_y else P[am, i][k]))
            txt.append("%s %.1f Hz%s" % (CHANNELS[i], fpk, "" if ratio > 2 else "(山なし)"))
        self.peak_marks.setData([p[0] for p in peaks], [p[1] for p in peaks])
        rel = []
        ears = P[:, [0, 3]].mean(axis=1)
        tot = ears[(self.f >= 1) & (self.f <= 45)].sum()
        for name, lo, hi, _ in BANDS:
            rel.append("%s %2.0f%%" % (name.split()[0], 100 * ears[(self.f >= lo) & (self.f < hi)].sum() / tot))
        self.lbl.setText("α ピーク: " + "   ".join(txt) + "\n耳 2ch の帯域の割合: " + "   ".join(rel)
                         + "    | ノッチ %s | スペクトログラム: %s" % ("ON" if self.notch_on else "OFF",
                                                                SPEC_SRC[self.spec_key][0]))
        # 帯域ラベルをグラフ上端に
        yr = self.p_spec.viewRange()[1]
        for t, (_, lo, hi, _) in zip(self.band_labels, BANDS):
            t.setPos((lo + hi) / 2, yr[1])
        # スペクトログラム
        col = np.log10(P[: self.nf_spec, SPEC_SRC[self.spec_key][1]].mean(axis=1) + 1e-6)
        self.img = np.roll(self.img, -1, axis=0); self.img[-1] = col
        finite = self.img[np.isfinite(self.img)]
        lo, hi = (np.percentile(finite, 5), np.percentile(finite, 99.5)) if finite.size else (0, 1)
        self.img_item.setImage(np.nan_to_num(self.img.T, nan=lo), levels=(lo, hi), autoLevels=False)
        self.img_item.setRect(self.img_rect)   # 画像を入れた後でないと座標が効かない
        self.p_sg.setTitle("スペクトログラム: %s   (明るい = 強い。目を閉じると 8〜13 Hz に帯が出る)"
                           % SPEC_SRC[self.spec_key][0])

    # ------------------------------------------------------------------
    def keyPressEvent(self, ev) -> None:  # noqa: N802
        k = ev.text().lower()
        if k == "q":
            self.close()
        elif k in SPEC_SRC:
            self.spec_key = k
            self.img[:] = np.nan
        elif k == "n":
            self.notch_on = not self.notch_on
        elif k == "l":
            self.log_y = not self.log_y
            self.p_spec.setLabel("left", "パワー log10(µV²/Hz)" if self.log_y else "パワー µV²/Hz")
            self.p_spec.enableAutoRange(axis="y", enable=True)
        elif k == "z":
            self._reset_zoom()
        elif k == "f":
            self.showNormal() if self.isFullScreen() else self.showFullScreen()
        super().keyPressEvent(ev)

    def closeEvent(self, ev) -> None:  # noqa: N802
        for t in self._timers:
            t.stop()
        try:
            self.src.stop()
        except Exception:
            pass
        super().closeEvent(ev)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["lsl", "sim"], default="lsl")
    ap.add_argument("--notch", type=float, default=50.0)
    ap.add_argument("--snapshot", help="(テスト用) 指定秒後にこの PNG に保存して終了")
    ap.add_argument("--after", type=float, default=12.0)
    ap.add_argument("--sim-eyes-closed-at", type=float, default=None, help="(テスト用) sim で目を閉じる秒")
    a = ap.parse_args()
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    src = make_source(a.source, timeout=15.0) if a.source == "lsl" else make_source("sim", seed=0)
    src.start()
    win = SpectrumView(src, notch_hz=a.notch)
    win.show()
    if a.source == "sim" and a.sim_eyes_closed_at is not None:
        QtCore.QTimer.singleShot(int(a.sim_eyes_closed_at * 1000), lambda: setattr(src, "eyes_closed", True))
    if a.snapshot:
        def snap():
            win.grab().save(a.snapshot); print("saved", a.snapshot); win.close()
        QtCore.QTimer.singleShot(int(a.after * 1000), snap)
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
