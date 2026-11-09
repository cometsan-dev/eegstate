"""リアルタイムダッシュボード (PyQt6 + pyqtgraph)。

左: 生波形 4ch / 帯域パワー / 指標の履歴 (60s)
右: 状態 (RELAX / NEUTRAL / FOCUS) ・ 目閉じ ・ 噛みしめ ・ イベントログ ・ ベースライン進捗

キー / マウス:
  a  生波形の縦軸オートスケール切替      r  自動ベースライン取り直し
  z  拡大・移動を元に戻す                f  全画面切替
  q  終了
  ホイール = 拡大縮小, ドラッグ = 移動, ダブルクリック = そのグラフだけ大きく表示 (もう一度で戻る)
  [sim のみ] 1/2/3/4 = relax/neutral/focus/drowsy, c 目閉じ切替, b まばたき,
             d 二回まばたき, j 噛みしめ, n 自然まばたき切替, 5-8 電極不良切替 (TP9/AF7/AF8/TP10)
"""
from __future__ import annotations

import time
from typing import Optional

import numpy as np
import pyqtgraph as pg
from PyQt6 import QtCore, QtGui, QtWidgets

from .processing import BAND_NAMES, CHANNELS, Snapshot, StateEngine
from .sources import BaseSource, SimSource

STATE_COLORS = {"RELAX": "#3b82f6", "NEUTRAL": "#6b7280", "FOCUS": "#f59e0b"}
CH_COLORS = ["#60a5fa", "#f472b6", "#fb923c", "#34d399"]
QUALITY_COLORS = {0: "#22c55e", 1: "#eab308", 2: "#ef4444"}
# 指標グラフの線の色 (互いに見分けやすい組み合わせ)
IDX_COLORS = {"alpha": "#a78bfa", "eng": "#f59e0b", "theta": "#22d3ee"}
EVENT_LABELS = {
    "blink": "まばたき", "double_blink": "まばたき×2", "jaw": "噛みしめ", "double_jaw": "噛みしめ×2",
    "eyes_closed": "目を閉じた", "eyes_open": "目を開けた", "drowsy": "眠気?",
}


class Dashboard(QtWidgets.QMainWindow):
    def __init__(self, source: BaseSource, engine: StateEngine, title: str = "eegstate"):
        super().__init__()
        self.source = source
        self.engine = engine
        self.autoscale = False
        self._n_events_seen = 0
        self._last_flash = 0.0
        self.setWindowTitle(title)
        self.resize(1400, 820)
        pg.setConfigOptions(antialias=False, background="#0f1115", foreground="#d1d5db")
        self._build()
        self.timer_data = QtCore.QTimer(self)
        self.timer_data.timeout.connect(self._pump)
        self.timer_data.start(20)
        self.timer_ui = QtCore.QTimer(self)
        self.timer_ui.timeout.connect(self._refresh)
        self.timer_ui.start(50)
        self.setFocusPolicy(QtCore.Qt.FocusPolicy.StrongFocus)

    # ------------------------------------------------------------------
    def _build(self) -> None:
        central = QtWidgets.QWidget()
        self.setCentralWidget(central)
        root = QtWidgets.QHBoxLayout(central)
        root.setContentsMargins(6, 6, 6, 6)

        # ---- 左: グラフ ----
        self.glw = pg.GraphicsLayoutWidget()
        root.addWidget(self.glw, stretch=4)
        self.raw_plots, self.raw_curves = [], []
        for i, ch in enumerate(CHANNELS):
            p = self.glw.addPlot(row=i, col=0)
            p.setYRange(-200, 200)
            p.setXRange(-self.engine.cfg.raw_view_s, 0)
            p.setMouseEnabled(x=True, y=True)
            p.hideButtons()
            p.showGrid(x=False, y=True, alpha=0.15)
            p.setLabel("left", ch, units="µV")
            if i < len(CHANNELS) - 1:
                p.hideAxis("bottom")
            else:
                p.setLabel("bottom", "秒")
            c = p.plot(pen=pg.mkPen(CH_COLORS[i], width=1))
            self.raw_plots.append(p)
            self.raw_curves.append(c)
            self.glw.ci.layout.setRowStretchFactor(i, 2)

        self.band_plot = self.glw.addPlot(row=len(CHANNELS), col=0)
        self.band_plot.setTitle("帯域パワー log10(µV²)   ■TP9 ■AF7 ■AF8 ■TP10")
        self.band_plot.setMouseEnabled(x=False, y=True)
        self.band_plot.hideButtons()
        self.band_plot.setYRange(-1, 4)
        ax = self.band_plot.getAxis("bottom")
        ax.setTicks([[(j, b) for j, b in enumerate(BAND_NAMES)]])
        self.band_items = []
        w = 0.18
        for c in range(len(CHANNELS)):
            x = np.arange(len(BAND_NAMES)) + (c - 1.5) * w
            item = pg.BarGraphItem(x=x, height=np.zeros(len(BAND_NAMES)), width=w * 0.9,
                                   brush=CH_COLORS[c], pen=None)
            self.band_plot.addItem(item)
            self.band_items.append(item)
        self.glw.ci.layout.setRowStretchFactor(len(CHANNELS), 3)

        self.idx_plot = self.glw.addPlot(row=len(CHANNELS) + 1, col=0)
        self.idx_plot.setTitle("指標 (ベースラインからの z スコア)")
        self.idx_plot.setMouseEnabled(x=True, y=True)
        self.idx_plot.hideButtons()
        self.idx_plot.setXRange(-self.engine.cfg.history_s, 0)
        self.idx_plot.setYRange(-4, 4)
        self.idx_plot.enableAutoRange(axis="y", enable=True)
        self.idx_plot.setLimits(minYRange=8)
        self.idx_plot.showGrid(x=False, y=True, alpha=0.15)
        self.idx_plot.addLegend(offset=(10, 5))
        self.idx_plot.setLabel("bottom", "秒")
        thr = self.engine.cfg
        for y, col, name, lx in ((thr.eng_hi_z, STATE_COLORS["FOCUS"], "FOCUS", 0.84),
                                 (thr.eng_lo_z, STATE_COLORS["RELAX"], "RELAX", 0.98),
                                 (thr.eyes_closed_z, IDX_COLORS["alpha"], "目閉じ", 0.70)):
            style = QtCore.Qt.PenStyle.DotLine if name == "目閉じ" else QtCore.Qt.PenStyle.DashLine
            self.idx_plot.addItem(pg.InfiniteLine(
                pos=y, angle=0, pen=pg.mkPen(col, style=style), label=name,
                labelOpts={"position": lx, "color": col, "anchors": [(1, 1), (1, 1)]}))
        self.c_alpha = self.idx_plot.plot(pen=pg.mkPen(IDX_COLORS["alpha"], width=2), name="α比 (目閉じ)")
        self.c_eng = self.idx_plot.plot(pen=pg.mkPen(IDX_COLORS["eng"], width=2), name="集中度 β/(α+θ)")
        self.c_theta = self.idx_plot.plot(pen=pg.mkPen(IDX_COLORS["theta"], width=1.5), name="θ指標 (眠気, 実験的)")
        self.glw.ci.layout.setRowStretchFactor(len(CHANNELS) + 1, 3)
        # ダブルクリックで 1 枚だけ大きく表示するための並び (上から順, 伸縮比)
        self._panels = [(p, 2) for p in self.raw_plots] + [(self.band_plot, 3), (self.idx_plot, 3)]
        self._solo = None
        self.glw.scene().sigMouseClicked.connect(self._on_scene_click)

        # ---- 右: 状態パネル ----
        side = QtWidgets.QWidget()
        side.setFixedWidth(360)
        sl = QtWidgets.QVBoxLayout(side)
        sl.setSpacing(8)
        root.addWidget(side, stretch=0)

        self.lbl_state = QtWidgets.QLabel("—")
        self.lbl_state.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        self.lbl_state.setMinimumHeight(110)
        self.lbl_state.setFont(QtGui.QFont("Sans", 34, QtGui.QFont.Weight.Bold))
        sl.addWidget(self.lbl_state)

        self.lbl_candidate = QtWidgets.QLabel("")
        self.lbl_candidate.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        sl.addWidget(self.lbl_candidate)
        self.bar_candidate = QtWidgets.QProgressBar()
        self.bar_candidate.setRange(0, 100)
        self.bar_candidate.setTextVisible(False)
        self.bar_candidate.setFixedHeight(8)
        sl.addWidget(self.bar_candidate)

        flags = QtWidgets.QHBoxLayout()
        self.lbl_eyes = self._flag("目閉じ")
        self.lbl_jaw = self._flag("噛みしめ")
        self.lbl_drowsy = self._flag("眠気?")
        for w_ in (self.lbl_eyes, self.lbl_jaw, self.lbl_drowsy):
            flags.addWidget(w_)
        sl.addLayout(flags)

        self.lbl_flash = QtWidgets.QLabel("")
        self.lbl_flash.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        self.lbl_flash.setFont(QtGui.QFont("Sans", 22, QtGui.QFont.Weight.Bold))
        self.lbl_flash.setMinimumHeight(44)
        sl.addWidget(self.lbl_flash)

        self.lbl_proba = QtWidgets.QLabel("")
        self.lbl_proba.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        sl.addWidget(self.lbl_proba)

        sl.addWidget(QtWidgets.QLabel("イベント"))
        self.list_events = QtWidgets.QListWidget()
        self.list_events.setMaximumHeight(190)
        sl.addWidget(self.list_events)

        self.lbl_counts = QtWidgets.QLabel("")
        sl.addWidget(self.lbl_counts)
        self.lbl_status = QtWidgets.QLabel("")
        self.lbl_status.setWordWrap(True)
        sl.addWidget(self.lbl_status)
        self.bar_baseline = QtWidgets.QProgressBar()
        self.bar_baseline.setRange(0, 100)
        self.bar_baseline.setFormat("ベースライン %p%")
        sl.addWidget(self.bar_baseline)

        sl.addStretch(1)
        help_txt = ("a:縦軸オート  r:ベースライン取り直し  z:拡大を戻す  f:全画面  q:終了\n"
                    "ホイール:拡大縮小  ドラッグ:移動  ダブルクリック:そのグラフだけ大きく")
        if isinstance(self.source, SimSource):
            help_txt += ("\n[sim] 1/2/3/4 relax/neutral/focus/drowsy  c:目閉じ  b:まばたき  d:×2\n"
                         "      j:噛みしめ  n:自然まばたき  5-8:電極不良")
        lbl_help = QtWidgets.QLabel(help_txt)
        lbl_help.setStyleSheet("color:#9ca3af; font-size:11px;")
        sl.addWidget(lbl_help)
        central.setStyleSheet("background:#0f1115; color:#e5e7eb;")

    @staticmethod
    def _flag(text: str) -> QtWidgets.QLabel:
        lbl = QtWidgets.QLabel(text)
        lbl.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        lbl.setMinimumHeight(34)
        lbl.setStyleSheet("background:#1f2937; color:#6b7280; border-radius:6px;")
        return lbl

    # ------------------------------------------------------------------
    def _pump(self) -> None:
        try:
            chunk = self.source.read()
        except Exception as e:  # pragma: no cover - 入力側の例外は表示だけ
            self.lbl_status.setText("入力エラー: %s" % e)
            return
        if chunk is None:
            return
        x, ts = chunk
        self.engine.process(x, ts)

    def _refresh(self) -> None:
        s: Snapshot = self.engine.snapshot()
        # 生波形
        if s.raw.shape[0]:
            for i, c in enumerate(self.raw_curves):
                c.setData(s.raw_ts, s.raw[:, i])
            if self.autoscale:
                for p in self.raw_plots:
                    p.enableAutoRange(axis="y", enable=True)
        for i, p in enumerate(self.raw_plots):
            col = QUALITY_COLORS[s.quality[i]]
            p.setLabel("left", '<span style="color:%s">●</span> %s' % (col, CHANNELS[i]), units="µV")
        # 帯域パワー
        if np.all(np.isfinite(s.bands_log)):
            for c, item in enumerate(self.band_items):
                item.setOpts(height=s.bands_log[c])
        # 指標
        if s.history.shape[0] > 1:
            self.c_alpha.setData(s.history_t, s.history[:, 0])
            self.c_eng.setData(s.history_t, s.history[:, 1])
            self.c_theta.setData(s.history_t, s.history[:, 2])
        # 状態
        if s.eyes_closed:
            txt, col = "目閉じ", "#8b5cf6"
        else:
            txt, col = s.state, STATE_COLORS.get(s.state, "#6b7280")
        if not s.baseline_ready:
            txt, col = "ベースライン中", "#374151"
        self.lbl_state.setText(txt)
        self.lbl_state.setStyleSheet("background:%s; color:white; border-radius:10px;" % col)
        if s.candidate != s.state and s.baseline_ready and not s.eyes_closed:
            self.lbl_candidate.setText("→ %s になりそう" % s.candidate)
            self.bar_candidate.setValue(int(s.candidate_progress * 100))
        else:
            self.lbl_candidate.setText("")
            self.bar_candidate.setValue(0)
        self._set_flag(self.lbl_eyes, s.eyes_closed, "#8b5cf6")
        self._set_flag(self.lbl_jaw, s.jaw_active, "#ef4444")
        self._set_flag(self.lbl_drowsy, s.drowsy, "#eab308")
        if s.proba:
            self.lbl_proba.setText("LDA  RELAX %.0f%%  NEUTRAL %.0f%%  FOCUS %.0f%%" % tuple(100 * p for p in s.proba))
        # イベント
        n_ev = self.engine.n_events_total
        if n_ev != self._n_events_seen:
            self._n_events_seen = n_ev
            self.list_events.clear()
            for t, name in reversed(s.events):
                self.list_events.addItem("%7.1fs  %s" % (t, EVENT_LABELS.get(name, name)))
            if s.events:
                last = s.events[-1][1]
                self.lbl_flash.setText(EVENT_LABELS.get(last, last))
                self.lbl_flash.setStyleSheet("color:#f8fafc; background:#374151; border-radius:8px;")
                self._last_flash = time.time()
        if self.lbl_flash.text() and time.time() - self._last_flash > 1.2:
            self.lbl_flash.setText("")
            self.lbl_flash.setStyleSheet("")
        self.lbl_counts.setText("まばたき %d (×2: %d)   噛みしめ %d (×2: %d)   目閉じ %d" % (
            s.counts.get("blink", 0), s.counts.get("double_blink", 0), s.counts.get("jaw", 0),
            s.counts.get("double_jaw", 0), s.counts.get("eyes_closed", 0)))
        self.bar_baseline.setValue(int(s.baseline_progress * 100))
        calib = "キャリブ済" if self.engine.calib.eng_mean is not None else "自動ベースライン"
        self.lbl_status.setText("%s | %s | 判定: %s | %.0fs | 集中度z %.2f  α比z %.2f  θz %.2f" % (
            self.source.info(), calib, s.mode, s.elapsed, s.engagement_z, s.alpha_ratio_z, s.theta_z))

    # ------------------------------------------------------------------
    def _on_scene_click(self, ev) -> None:
        if not ev.double():
            return
        pos = ev.scenePos()
        for item, _ in self._panels:
            if item.isVisible() and item.sceneBoundingRect().contains(pos):
                self._toggle_solo(item)
                ev.accept()
                return

    def _toggle_solo(self, item) -> None:
        lay = self.glw.ci
        for p, _ in self._panels:
            if p.scene() is not None and p in lay.items:
                lay.removeItem(p)
        n = len(self._panels)
        if self._solo is None:
            self._solo = item
            lay.addItem(item, row=0, col=0)
            for r in range(n):
                lay.layout.setRowStretchFactor(r, 1 if r == 0 else 0)
            item.showAxis("bottom")
        else:
            self._solo = None
            for r, (p, stretch) in enumerate(self._panels):
                lay.addItem(p, row=r, col=0)
                lay.layout.setRowStretchFactor(r, stretch)
            for i, p in enumerate(self.raw_plots):
                if i < len(self.raw_plots) - 1:
                    p.hideAxis("bottom")

    def _reset_zoom(self) -> None:
        for p in self.raw_plots:
            p.enableAutoRange(axis="y", enable=self.autoscale)
            if not self.autoscale:
                p.setYRange(-200, 200)
            p.setXRange(-self.engine.cfg.raw_view_s, 0)
        self.band_plot.setYRange(-1, 4)
        self.idx_plot.setXRange(-self.engine.cfg.history_s, 0)
        self.idx_plot.enableAutoRange(axis="y", enable=True)

    @staticmethod
    def _set_flag(lbl: QtWidgets.QLabel, on: bool, color: str) -> None:
        if on:
            lbl.setStyleSheet("background:%s; color:white; border-radius:6px; font-weight:bold;" % color)
        else:
            lbl.setStyleSheet("background:#1f2937; color:#6b7280; border-radius:6px;")

    # ------------------------------------------------------------------
    def keyPressEvent(self, ev: QtGui.QKeyEvent) -> None:  # noqa: N802
        k = ev.text().lower()
        if k == "q":
            self.close()
            return
        if k == "a":
            self.autoscale = not self.autoscale
            if not self.autoscale:
                for p in self.raw_plots:
                    p.enableAutoRange(axis="y", enable=False)
                    p.setYRange(-200, 200)
            return
        if k == "r":
            self.engine.reset_baseline()
            return
        if k == "z":
            self._reset_zoom()
            return
        if k == "f":
            self.showNormal() if self.isFullScreen() else self.showFullScreen()
            return
        src = self.source
        if isinstance(src, SimSource):
            if k in "1234":
                src.set_state({"1": "relax", "2": "neutral", "3": "focus", "4": "drowsy"}[k])
            elif k == "c":
                src.eyes_closed = not src.eyes_closed
            elif k == "b":
                src.blink()
            elif k == "d":
                src.double_blink()
            elif k == "j":
                src.jaw(0.6)
            elif k == "n":
                src.natural_blinks = not src.natural_blinks
            elif k in "5678":
                ch = "5678".index(k)
                src.bad_channels ^= {ch}
        super().keyPressEvent(ev)

    def closeEvent(self, ev: QtGui.QCloseEvent) -> None:  # noqa: N802
        self.timer_data.stop()
        self.timer_ui.stop()
        try:
            self.source.stop()
        except Exception:
            pass
        super().closeEvent(ev)


def run_dashboard(source: BaseSource, engine: StateEngine, title: str = "eegstate",
                  auto_quit_s: Optional[float] = None) -> int:
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    source.start()
    win = Dashboard(source, engine, title=title)
    win.show()
    if auto_quit_s:
        QtCore.QTimer.singleShot(int(auto_quit_s * 1000), win.close)
    return app.exec()
