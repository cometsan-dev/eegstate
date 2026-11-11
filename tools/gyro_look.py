"""ジャイロで視点を動かす (マイクラ用)。頭を振る速さ → マウスの移動量。

  下限: これより遅い頭の動きは無視する。ゆっくり正面に戻せば視点は戻らず、静止時のずれも消える
  上限: これより速く振っても、それ以上は速くしない
  倍率: 下限を超えた分の頭の角度 × 倍率 = 視点の角度

  python tools/gyro_look.py                                     # 試運転 (この画面の中の照準だけ動く)
  python tools/gyro_look.py --send                              # マイクラが前面のときだけマウスの移動量を送る
  python tools/fake_muse_lsl.py --scenario look &               # 実機なしの試験
  python tools/gyro_look.py --lsl-name FakeMuse

脳波の電極 (EEG) も届いていれば、次も使う (実体は筋電・眼電。tools/mc_inputs.py):
  噛みしめている間 → 左クリックを押しっぱなし (ブロックを壊す)。ゲーム中 (カーソルが隠れている) のときだけ
  二回まばたき     → 視点を水平に戻し、今の頭の向きを「正面」にする
  正面の目印       → マイクラの窓の上に、頭が正面からどれだけずれているかを重ねて出す
  集中ゲージ       → 耳の β/(θ+α) が較正の閾値を超えている間、W (前進) を押しっぱなし。これだけが脳波
                     g で較正 (ぼんやり 20 秒 → 暗算 20 秒、声で案内)。結果は data/gyro_look.json に残る
  起動直後の 8 秒で筋電と眼電の基準を取る (噛みしめずに、まばたきは普通に)

キー (このウィンドウが前面のとき):
  [ ]  下限 −/+ 5 度/秒     - =  上限 −/+ 25 度/秒     , .  倍率 −/+ 0.5
  x  左右の向きを反転     y  上下の向きを反転     p  上下を使う/使わない
  c  ずれの取り直し (2 秒静止)     s  送信 ON/OFF (--send のとき)     r  照準を中央に戻す
  j  噛みしめで破壊 ON/OFF     b  二回まばたきで水平 ON/OFF     o  正面の目印 ON/OFF
  k / l  噛みしめの閾値 −/+ 0.5 倍     e  筋電・眼電の基準の取り直し (8 秒)
  g  集中ゲージの較正 (40 秒)     n  集中で前進 ON/OFF
  f  全画面     q  終了
送信中でも、マイクラ以外のアプリを前面にすれば (Cmd+Tab) 止まる。設定は data/gyro_look.json に残る。
起動元のアプリにアクセシビリティの許可が要る (Claude Code からなら許可済み。Terminal から動かすなら別途)。
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import threading
import time
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pyqtgraph as pg
from PyQt6 import QtCore, QtWidgets

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
from mc_inputs import DetCfg, Detectors, EEGInlet, FocusMeter, HeadDir  # noqa: E402
if sys.platform == "win32":                       # Windows 版 (tools/win_compat.py)。Mac は今までどおり mouse_delta.py
    import win_compat  # noqa: E402
    from win_compat import MC_COUNTS_PER_DEG, NOHA_GAME_DIR, MouseDelta, Target  # noqa: E402
else:
    from mouse_delta import MC_COUNTS_PER_DEG, NOHA_GAME_DIR, MouseDelta, Target  # noqa: E402

SETTINGS = ROOT / "data" / "gyro_look.json"
HIST_S = 10.0
CALIB_S = 2.0
STALE_S = 0.3          # これより長くジャイロが来なければ止める
BIAS_TAU_S = 30.0      # 静かなときにずれをゆっくり追う時定数
YAW_COL, PITCH_COL = "#f87171", "#60a5fa"


@dataclass
class Settings:
    lo: float = 20.0          # 下限 (度/秒)
    hi: float = 200.0         # 上限 (度/秒)
    gain: float = 4.0         # 倍率
    flip_yaw: bool = False
    flip_pitch: bool = False
    use_pitch: bool = True
    yaw_axis: int = 2         # この Muse では z = 首振り
    pitch_axis: int = 1       # y = うなずき
    counts_per_deg: float = MC_COUNTS_PER_DEG
    jaw_attack: bool = True   # 噛みしめで左クリック (破壊)
    blink_level: bool = True  # 二回まばたきで水平に戻す
    overlay: bool = True      # 正面の目印
    jaw_on: float = 4.0       # 噛みしめ ON の倍率 (基準比)
    jaw_off: float = 2.5
    focus_forward: bool = True          # 集中ゲージが上がったら W (前進) を押しっぱなし
    focus_rest: Optional[float] = None  # 較正: ぼんやりの値 (中央値)
    focus_focus: Optional[float] = None # 較正: 集中 (暗算) の値
    focus_d: Optional[float] = None     # 較正: 2 つの差 ÷ ばらつき

    @classmethod
    def load(cls) -> "Settings":
        """SETTINGS (data/gyro_look.json か、--preset のときは data/presets/<名前>.json の "settings") を読む。"""
        try:
            d = json.loads(SETTINGS.read_text(encoding="utf-8"))
            d = d.get("settings", d)
            return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})
        except Exception:
            return cls()

    def save(self) -> None:
        SETTINGS.parent.mkdir(parents=True, exist_ok=True)
        try:
            cur = json.loads(SETTINGS.read_text(encoding="utf-8"))
        except Exception:
            cur = {}
        if "settings" in cur:               # プリセット: メモなどは残し、設定だけ書き換える
            cur["settings"] = asdict(self)
            cur["updated"] = time.strftime("%Y-%m-%d %H:%M")
            data = cur
        else:
            data = asdict(self)
        SETTINGS.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")


def say(text: str) -> None:
    if sys.platform == "win32":
        win_compat.say(text)
        return
    try:
        subprocess.Popen(["say", "-v", "Kyoko", text])
    except Exception:
        pass


def disable_app_nap() -> object:
    """macOS の App Nap (後ろに回ったアプリのタイマーを間引く省電力) を止める。
    止めないと、マイクラが前面のあいだ 10 ms ごとの処理が数百 ms〜秒単位に間引かれ、視点がガクガクになる。
    戻り値 (activity) を持ち続けている間だけ有効。
    Windows では、同じ役割の電力調整 (EcoQoS) の停止とタイマー 1 ms を行う (win_compat.disable_throttling)。"""
    if sys.platform == "win32":
        return win_compat.disable_throttling()
    if sys.platform != "darwin":
        return None
    try:
        import ctypes
        import ctypes.util
        objc = ctypes.cdll.LoadLibrary(ctypes.util.find_library("objc"))
        ctypes.cdll.LoadLibrary("/System/Library/Frameworks/Foundation.framework/Foundation")
        objc.objc_getClass.restype = ctypes.c_void_p
        objc.objc_getClass.argtypes = [ctypes.c_char_p]
        objc.sel_registerName.restype = ctypes.c_void_p
        objc.sel_registerName.argtypes = [ctypes.c_char_p]
        send = objc.objc_msgSend
        sel = lambda s: objc.sel_registerName(s.encode())  # noqa: E731
        f0 = ctypes.cast(send, ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p))
        fs = ctypes.cast(send, ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_char_p))
        fa = ctypes.cast(send, ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                                                ctypes.c_uint64, ctypes.c_void_p))
        info = f0(objc.objc_getClass(b"NSProcessInfo"), sel("processInfo"))
        reason = fs(objc.objc_getClass(b"NSString"), sel("stringWithUTF8String:"), b"Noha gyro_look: realtime mouse output")
        # NSActivityUserInitiated (0x00FFFFFF) | NSActivityLatencyCritical (0xFF00000000)
        act = fa(info, sel("beginActivityWithOptions:reason:"), 0x00FFFFFF | 0xFF00000000, reason)
        f0(act, sel("retain"))
        return act
    except Exception as e:
        print("App Nap を止められませんでした:", e, flush=True)
        return None


def shape(v: float, lo: float, hi: float) -> float:
    """下限を引き、上限で頭打ちにする。|v| < lo なら 0。"""
    return float(np.sign(v) * np.clip(abs(v) - lo, 0.0, max(hi - lo, 0.0)))


class GyroInlet:
    def __init__(self, name: str, timeout: float):
        import pylsl
        if sys.platform == "win32":            # muselsl (type=GYRO) と BlueMuse (type=Gyroscope) の両方を探す
            s = win_compat.resolve_stream(name, "GYRO", timeout)
        else:
            s = pylsl.resolve_bypred("name='%s' and type='GYRO'" % name, 1, timeout)
        if not s:
            raise RuntimeError("LSL の GYRO ストリーム (name=%s) が見つかりません。muselsl stream に --gyro を付けて起動" % name)
        self.inlet = pylsl.StreamInlet(s[0], max_chunklen=4)

    def pull(self):
        d, _ = self.inlet.pull_chunk(timeout=0.0, max_samples=1024)
        return np.asarray(d, dtype=float) if d else None


class FrontGuide(QtWidgets.QWidget):
    """マイクラの窓の上に重ねる小さな目印。中央の輪 = 画面の正面、点 = 今の頭の向き。"""

    W, H = 280, 116

    def __init__(self):
        super().__init__(None, QtCore.Qt.WindowType.Tool | QtCore.Qt.WindowType.FramelessWindowHint
                         | QtCore.Qt.WindowType.WindowStaysOnTopHint | QtCore.Qt.WindowType.WindowDoesNotAcceptFocus
                         | QtCore.Qt.WindowType.WindowTransparentForInput)
        for a in ("WA_TranslucentBackground", "WA_ShowWithoutActivating", "WA_MacAlwaysShowToolWindow"):
            if hasattr(QtCore.Qt.WidgetAttribute, a):
                self.setAttribute(getattr(QtCore.Qt.WidgetAttribute, a), True)
        self.resize(self.W, self.H)
        self.yaw = self.pitch = 0.0
        self.lines = ["", ""]

    def pin_on_top(self) -> None:
        """macOS: ほかのアプリ (マイクラ) が前面でも隠れず、いちばん手前に出し、クリックは素通りさせる。
        Qt の補助ウィンドウは、自分のアプリが前面でないと隠れるため、NSWindow を直接設定する。"""
        if sys.platform != "darwin" or getattr(self, "_pinned", False):
            return
        try:
            import ctypes
            import ctypes.util
            objc = ctypes.cdll.LoadLibrary(ctypes.util.find_library("objc"))
            objc.sel_registerName.restype = ctypes.c_void_p
            objc.sel_registerName.argtypes = [ctypes.c_char_p]
            send = objc.objc_msgSend

            def call(obj, sel, argtype=None, arg=None, restype=ctypes.c_void_p):
                types = [ctypes.c_void_p, ctypes.c_void_p] + ([argtype] if argtype else [])
                f = ctypes.cast(send, ctypes.CFUNCTYPE(restype, *types))
                s = objc.sel_registerName(sel.encode())
                return f(obj, s, arg) if argtype else f(obj, s)
            win = call(int(self.winId()), "window")
            if not win:
                return
            call(win, "setHidesOnDeactivate:", ctypes.c_bool, False, None)
            call(win, "setLevel:", ctypes.c_long, 101, None)               # ポップアップメニューと同じ高さ
            # どのデスクトップにも出す・動かない・Cmd+Tab やステージマネージャの対象にしない・全画面の上にも出す
            call(win, "setCollectionBehavior:", ctypes.c_ulong, (1 << 0) | (1 << 4) | (1 << 6) | (1 << 8), None)
            call(win, "setIgnoresMouseEvents:", ctypes.c_bool, True, None)
            self._pinned = True
        except Exception as e:
            print("目印を手前に固定できませんでした:", e, flush=True)
            self._pinned = True

    def set_state(self, yaw: float, pitch: float, lines: list) -> None:
        self.yaw, self.pitch, self.lines = yaw, pitch, lines
        self.update()

    def paintEvent(self, ev) -> None:  # noqa: N802
        from PyQt6 import QtGui
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
        p.setPen(QtCore.Qt.PenStyle.NoPen)
        p.setBrush(QtGui.QColor(0, 0, 0, 120))
        p.drawRoundedRect(0, 0, self.W, self.H, 10, 10)
        cx, cy, s = 52, self.H / 2, 1.2               # 1° = 1.2 px、±35° まで
        ok = abs(self.yaw) < 6 and abs(self.pitch) < 6
        col = QtGui.QColor("#22c55e") if ok else QtGui.QColor("#f59e0b")
        p.setPen(QtGui.QPen(QtGui.QColor(255, 255, 255, 160), 1.5))
        p.setBrush(QtCore.Qt.BrushStyle.NoBrush)
        p.drawEllipse(QtCore.QPointF(cx, cy), 9, 9)
        p.drawLine(QtCore.QPointF(cx - 44, cy), QtCore.QPointF(cx + 44, cy))
        p.drawLine(QtCore.QPointF(cx, cy - 40), QtCore.QPointF(cx, cy + 40))
        dx = float(np.clip(self.yaw, -35, 35)) * s
        dy = -float(np.clip(self.pitch, -33, 33)) * s
        p.setPen(QtCore.Qt.PenStyle.NoPen)
        p.setBrush(col)
        p.drawEllipse(QtCore.QPointF(cx + dx, cy + dy), 7, 7)
        p.setPen(QtGui.QColor("#ffffff"))
        f = p.font(); f.setPointSize(12); p.setFont(f)
        p.drawText(QtCore.QRectF(108, 10, self.W - 114, 24), "正面" if ok else "頭: %s%.0f° %s%.0f°" % (
            "右" if self.yaw >= 0 else "左", abs(self.yaw), "上" if self.pitch >= 0 else "下", abs(self.pitch)))
        f.setPointSize(11); p.setFont(f)
        for i, t in enumerate(self.lines[:3]):
            p.drawText(QtCore.QRectF(108, 36 + i * 22, self.W - 114, 22), t)
        p.end()


class GyroLook(QtWidgets.QMainWindow):
    def __init__(self, inlet: GyroInlet, send: bool, app_pat: str, tap: str, game_dir: str = NOHA_GAME_DIR,
                 eeg: "EEGInlet | None" = None, dir_model: Optional[str] = None):
        super().__init__()
        self.inl = inlet
        self.cfg = Settings.load()
        self.eeg = eeg
        self.det = Detectors(eeg.fs, cfg=DetCfg(jaw_on=self.cfg.jaw_on, jaw_off=self.cfg.jaw_off)) if eeg else None
        self.focus = FocusMeter(eeg.fs) if eeg else None
        if self.focus and self.cfg.focus_rest is not None and self.cfg.focus_focus is not None:
            self.focus.set_calib(self.cfg.focus_rest, self.cfg.focus_focus)
        self.forward = False                   # W を押しているか
        self.dirdec = None                     # 方向の合図の録音で学習した、脳波から方向を当てる部品
        self.dir_held: Optional[str] = None    # いま押している方向 (前/後ろ/左/右)
        if dir_model and eeg:
            from dir_decoder import LiveDirDecoder
            self.dirdec = LiveDirDecoder(dir_model)
            self.cfg.focus_forward = False     # 集中ゲージの前進とぶつからないよう、この起動では止める (保存はしない)
            print("方向の学習: %s  ブロックをまたいだ正解率 %.1f%%" % (dir_model, 100 * self.dirdec.cv_acc), flush=True)
        self.fcal: Optional[dict] = None       # 集中ゲージの較正中の状態
        self.head = HeadDir()
        self.attacking = False
        self.in_game = False
        self.win_bounds = None
        self.flash = ("", 0.0)
        self.events = deque(maxlen=6)
        self.motion_until = 0.0
        self.guide = FrontGuide()
        self.send_allowed = send
        self.send_on = send
        self.md = MouseDelta(tap) if send else None
        self.target = Target(app_pat, game_dir)
        self.front = ""
        self.front_ok = False
        self.recent = deque(maxlen=3)          # 平滑化用 (約 60 ms)
        self.n_samples = 0
        self.rate_t0, self.rate_n, self.rate = time.time(), 0, 0.0
        self.last_rx = 0.0
        self.bias = np.zeros(3)
        self.calib = []                        # 取り直し中のサンプル
        self.calibrating = True
        self.yaw = 0.0                         # 仮想の視点 (度)。右が +, 上が +
        self.pitch = 0.0
        self.sent_counts = 0
        self.hist = deque()
        self.t_start = time.time()
        self.t_last = time.time()
        self.t_print = 0.0
        self.state = ""
        self.setWindowTitle("Noha — ジャイロ視点 (%s)" % ("送信あり" if send else "試運転"))
        self.resize(1250, 800)
        pg.setConfigOptions(antialias=True, background="#0f1115", foreground="#d1d5db")
        self._build()
        self._apply_cfg()
        if send:
            threading.Thread(target=self._watch_front, daemon=True).start()
        self._nap = disable_app_nap()
        self.gap_max = 0.0                     # 処理の間隔の最大 (1 秒ごとに表示してリセット)
        t1 = QtCore.QTimer(self); t1.setTimerType(QtCore.Qt.TimerType.PreciseTimer)
        t1.timeout.connect(self._step); t1.start(10)
        t2 = QtCore.QTimer(self); t2.timeout.connect(self._draw); t2.start(50)
        self._timers = (t1, t2)

    # ------------------------------------------------------------------
    def _build(self) -> None:
        w = QtWidgets.QWidget(); self.setCentralWidget(w)
        w.setStyleSheet("background:#0f1115; color:#e5e7eb;")
        root = QtWidgets.QHBoxLayout(w)
        glw = pg.GraphicsLayoutWidget(); root.addWidget(glw, stretch=3)

        p = glw.addPlot(row=0, col=0)
        p.setTitle("頭の回転の速さ (度/秒)  灰色の帯 = 下限より遅い (無視)、点線 = 上限", size="10pt")
        p.setXRange(-HIST_S, 0); p.showGrid(x=False, y=True, alpha=0.15); p.setMouseEnabled(x=False, y=True)
        p.addLegend(offset=(5, 2), labelTextSize="9pt")
        self.band = pg.LinearRegionItem(values=(-20, 20), orientation="horizontal", movable=False,
                                        brush=pg.mkBrush(156, 163, 175, 45), pen=pg.mkPen(None))
        p.addItem(self.band)
        dash = pg.mkPen("#9ca3af", style=QtCore.Qt.PenStyle.DashLine)
        self.hi_lines = [pg.InfiniteLine(pos=s * 200, angle=0, pen=dash) for s in (1, -1)]
        for ln in self.hi_lines:
            p.addItem(ln)
        self.c_yaw = p.plot(pen=pg.mkPen(YAW_COL, width=2), name="左右 (首振り)")
        self.c_pitch = p.plot(pen=pg.mkPen(PITCH_COL, width=1.5), name="上下 (うなずき)")
        self.p_rate = p

        v = glw.addPlot(row=1, col=0)
        v.setTitle("仮想の視点 (マイクラで向く方向)  横 = 左右の角度、縦 = 上下の角度", size="10pt")
        v.setXRange(-180, 180); v.setYRange(-90, 90); v.setMouseEnabled(x=False, y=False); v.hideButtons()
        v.showGrid(x=True, y=True, alpha=0.15)
        v.getAxis("bottom").setTicks([[(x, "%+d°" % x if x else "正面") for x in range(-180, 181, 45)]])
        v.getAxis("left").setTicks([[(y, "%+d°" % y if y else "水平") for y in range(-90, 91, 30)]])
        self.trail = pg.ScatterPlotItem(size=5, pen=None)
        self.dot = pg.ScatterPlotItem(size=22, pen=pg.mkPen("#ffffff", width=2), brush=pg.mkBrush("#f59e0b"))
        v.addItem(self.trail); v.addItem(self.dot)
        glw.ci.layout.setRowStretchFactor(0, 1); glw.ci.layout.setRowStretchFactor(1, 1)

        side = QtWidgets.QWidget(); side.setFixedWidth(400); root.addWidget(side)
        sl = QtWidgets.QVBoxLayout(side)
        self.lbl_send = QtWidgets.QLabel(""); self.lbl_send.setWordWrap(True)
        self.lbl_send.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter); self.lbl_send.setMinimumHeight(64)
        sl.addWidget(self.lbl_send)
        self.lbl_cfg = QtWidgets.QLabel(""); self.lbl_cfg.setStyleSheet("font-size:17px;"); sl.addWidget(self.lbl_cfg)
        self.lbl_now = QtWidgets.QLabel(""); self.lbl_now.setStyleSheet("font-size:14px; color:#d1d5db;")
        self.lbl_now.setWordWrap(True); sl.addWidget(self.lbl_now)
        sl.addStretch(1)
        hl = QtWidgets.QLabel(
            "[ ] 下限 −/+5　 - = 上限 −/+25　 , . 倍率 −/+0.5\n"
            "x 左右反転　 y 上下反転　 p 上下を使う/使わない\n"
            "c ずれの取り直し (2 秒じっと)　 r 照準を中央へ\n"
            "s 送信 ON/OFF (--send のとき)　 f 全画面　 q 終了\n"
            "j 噛みしめで破壊　 b 二回まばたきで水平　 o 正面の目印\n"
            "k l 噛みしめの閾値 −/+　 e 筋電・眼電の基準を取り直す (8 秒)\n"
            "g 集中ゲージの較正 (ぼんやり 20 秒 → 暗算 20 秒)　 n 集中で前進\n\n"
            "頭をさっと振ると大きく回り、ゆっくり戻すと戻らない。\n"
            "送信中は、マイクラ以外を前面にすると止まる (Cmd+Tab)。")
        hl.setStyleSheet("color:#9ca3af; font-size:12px;"); sl.addWidget(hl)

    def _apply_cfg(self) -> None:
        c = self.cfg
        self.band.setRegion((-c.lo, c.lo))
        self.hi_lines[0].setValue(c.hi); self.hi_lines[1].setValue(-c.hi)
        self.p_rate.setYRange(-c.hi * 1.25, c.hi * 1.25)
        self.lbl_cfg.setText(
            "下限 <b>%.0f</b> 度/秒　 [ ]<br>上限 <b>%.0f</b> 度/秒　 - =<br>倍率 <b>×%.1f</b>　 , .<br>"
            "左右 %s (x)<br>上下 %s%s (p / y)" % (
                c.lo, c.hi, c.gain, "反転" if c.flip_yaw else "そのまま",
                "使う" if c.use_pitch else "使わない", "・反転" if (c.use_pitch and c.flip_pitch) else ""))

    def _watch_front(self) -> None:
        n = 0
        while True:
            self.front_ok, self.front = self.target.check()
            if self.front_ok and n % 5 == 0:     # 窓の位置 (目印を重ねる場所) は 2 秒ごと
                self.win_bounds = self.target.window_bounds()
            n += 1
            time.sleep(0.4)

    # ------------------------------------------------------------------
    def _step(self) -> None:
        now = time.time()
        self.gap_max = max(self.gap_max, now - self.t_last)
        dt = min(now - self.t_last, 0.1)
        self.t_last = now
        d = self.inl.pull()
        if d is not None:
            for row in d[:, :3]:
                self.recent.append(row)
                if self.calibrating:
                    self.calib.append(row)
            self.n_samples += len(d); self.rate_n += len(d); self.last_rx = now
        if now - self.rate_t0 >= 1.0:
            self.rate = self.rate_n / (now - self.rate_t0); self.rate_t0, self.rate_n = now, 0
        if self.calibrating and len(self.calib) >= int(52 * CALIB_S):
            arr = np.array(self.calib)
            if np.any(arr.std(axis=0) > 4.0):      # 測っている間に頭が動いた → 測り直す
                print("ずれの測定中に動いたので測り直します (揺れ %s 度/秒)" % np.round(arr.std(axis=0), 1), flush=True)
                self.calib = []
            else:
                self.bias = np.median(arr, axis=0)
                self.calibrating = False; self.calib = []
                print("ずれ (bias) = x %+.2f  y %+.2f  z %+.2f 度/秒" % tuple(self.bias), flush=True)

        c = self.cfg
        fresh = (now - self.last_rx) < STALE_S and len(self.recent) > 0
        yaw_rate = pitch_rate = 0.0
        if fresh and not self.calibrating:
            raw = np.mean(np.array(self.recent), axis=0)
            w = raw - self.bias
            if np.all(np.abs(w) < c.lo * 0.4):  # 静かなときだけ、ずれをゆっくり追う
                self.bias += (raw - self.bias) * (dt / BIAS_TAU_S)
            yaw_rate = float(w[c.yaw_axis]) * (-1 if c.flip_yaw else 1)
            pitch_rate = float(w[c.pitch_axis]) * (-1 if c.flip_pitch else 1)
        cam_yaw = c.gain * shape(yaw_rate, c.lo, c.hi)
        cam_pitch = c.gain * shape(pitch_rate, c.lo, c.hi) if c.use_pitch else 0.0
        self.yaw = (self.yaw + cam_yaw * dt + 180.0) % 360.0 - 180.0
        self.pitch = float(np.clip(self.pitch + cam_pitch * dt, -90.0, 90.0))

        # 送信
        if not self.send_allowed:
            self.state = "dry"
        elif not self.send_on:
            self.state = "off"
        elif self.calibrating:
            self.state = "calib"
        elif not fresh:
            self.state = "stale"
        elif not self.front_ok:
            self.state = "wait"
        else:
            self.state = "send"
        if self.state == "send" and (cam_yaw or cam_pitch):
            ix, iy = self.md.move(cam_yaw * dt * c.counts_per_deg, -cam_pitch * dt * c.counts_per_deg)
            self.sent_counts += abs(ix) + abs(iy)
        elif self.md is not None:
            self.md.reset()

        # 頭の向き (正面の目印) と、噛みしめ・まばたき
        if fresh and not self.calibrating:
            self.head.update(yaw_rate, pitch_rate, dt)
        if abs(yaw_rate) > c.lo or abs(pitch_rate) > c.lo:
            self.motion_until = now + 0.3
        self.in_game = bool(self.state == "send" and not self.md.cursor_visible())
        if self.det is not None:
            x, t = self.eeg.pull()
            if x is not None:
                for kind, val in self.det.push(x, t, moving=now < self.motion_until):
                    self._on_event(kind, val, now)
                if self.dirdec is not None:
                    self.dirdec.push(x, now, blocked=self.det.jaw or now < self.motion_until)
            if self.dirdec is not None:
                want_dir = self.dirdec.choice if (self.in_game and self.dirdec.choice != "休み") else None
                if want_dir != self.dir_held:
                    self._dir_key(want_dir)
            if self.focus is not None:
                for kind, val in self.focus.update(self.det, moving=now < self.motion_until):
                    self._on_event(kind, val, now)
                self._fcal_step(now)
            want = bool(self.focus is not None and self.focus.on and c.focus_forward and self.in_game and self.fcal is None)
            if want != self.forward:
                self._forward(want, "集中 %.2f" % self.focus.level() if want else ("集中が下がった" if self.in_game else "ゲーム外"))
        if self.attacking and not self.in_game:      # メニューを開いた・前面が替わった → 離す
            self._attack(False, "ゲーム外")

        self.hist.append((now, yaw_rate, pitch_rate, self.yaw, self.pitch))
        while self.hist and now - self.hist[0][0] > HIST_S:
            self.hist.popleft()
        if now - self.t_print >= 1.0:
            self.t_print = now
            jr = float(max(self.det.ratio[0], self.det.ratio[3])) if (self.det and self.det.ready) else float("nan")
            fv = self.focus.value if self.focus else float("nan")
            fl = self.focus.level() if self.focus else float("nan")
            print("%6.1fs 頭 左右 %+6.1f 上下 %+6.1f 度/秒 → 視点 左右 %+6.1f° 上下 %+5.1f°  %s %s  ゲーム中=%s 噛みしめx%.1f%s"
                  "  間隔最大 %.0f ms  集中 %.3f (%.2f)%s%s" % (
                      now - self.t_start, yaw_rate, pitch_rate, self.yaw, self.pitch, self.state, self.front,
                      self.in_game, jr, " 破壊中" if self.attacking else "", 1000 * self.gap_max, fv, fl,
                      " 止め" if (self.focus and self.focus.frozen) else "", " 前進中" if self.forward else "")
                  + ("  脳波の向き %s %.2f%s" % (self.dirdec.choice, self.dirdec.p, " 押下中" if self.dir_held else "")
                     if self.dirdec else ""), flush=True)
            self.gap_max = 0.0

    # ------------------------------------------------------------------
    def _on_event(self, kind: str, val: dict, now: float) -> None:
        c = self.cfg
        note = ""
        if kind == "baseline_done":
            note = "基準 OK"
        elif kind == "jaw_down":
            if not c.jaw_attack:
                note = "(破壊 OFF)"
            elif self.in_game:
                self._attack(True, "噛みしめ x%.1f" % val.get("ratio", 0)); note = "→ 破壊"
            else:
                note = "(ゲーム外なので押さない)" if self.state == "send" else "(送らない: %s)" % self.state
        elif kind == "jaw_up":
            if self.attacking:
                self._attack(False, "噛みしめ終わり")
        elif kind == "double_blink":
            self.head.reset()
            if c.blink_level and self.state == "send":
                self._level_view(); note = "→ 水平に戻す"
            else:
                note = "(水平 OFF)" if not c.blink_level else "(送らない: %s)" % self.state
            self.flash = ("二回まばたき: 正面" if note.startswith("→") else "二回まばたき", now + 1.2)
        label = {"jaw_down": "噛みしめ", "jaw_up": "噛みしめ終わり", "blink": "まばたき",
                 "double_blink": "二回まばたき", "baseline_done": "筋電・眼電の基準",
                 "focus_on": "集中 ON", "focus_off": "集中 OFF"}.get(kind, kind)
        self.events.appendleft("%s %s %s %s" % (time.strftime("%H:%M:%S"), label, val if kind != "blink" else "", note))
        print("EVENT %s %s %s" % (kind, val, note), flush=True)

    def _attack(self, down: bool, why: str) -> None:
        if self.md is None:
            return
        self.md.button(down)
        self.attacking = down
        print("ATTACK %s (%s)" % ("down" if down else "up", why), flush=True)

    def _dir_key(self, cls: Optional[str]) -> None:
        """脳波で当てた方向のキーを押しっぱなしにする (前のキーは離す)。"""
        from dir_decoder import KEYCODE
        if self.md is None:
            return
        if self.dir_held is not None:
            self.md.key(KEYCODE[self.dir_held], False)
        if cls is not None:
            self.md.key(KEYCODE[cls], True)
        print("DIR %s → %s  確率 %s" % (self.dir_held, cls, self.dirdec.last if self.dirdec else ""), flush=True)
        self.dir_held = cls

    def _forward(self, down: bool, why: str) -> None:
        if self.md is None:
            return
        self.md.key(13, down)          # 13 = W
        self.forward = down
        print("FORWARD %s (%s)" % ("down" if down else "up", why), flush=True)

    # --- 集中ゲージの較正: ぼんやり 20 秒 → 暗算 20 秒 ---
    def start_focus_calib(self) -> None:
        if self.focus is None:
            print("脳波の電極が無いので較正できません", flush=True); return
        self.fcal = {"phase": "lead_rest", "t": time.time()}
        say("集中ゲージの較正をします。マイクラの画面を見たまま、20秒、ぼんやりしてください")
        print("FOCUS-CALIB start", flush=True)

    def _fcal_step(self, now: float) -> None:
        f = self.fcal
        if f is None:
            return
        el = now - f["t"]
        if f["phase"] == "lead_rest" and el >= 6.5:
            f.update(phase="rest", t=now); self.focus.collect = []
        elif f["phase"] == "rest" and el >= 20:
            f["rest"] = list(self.focus.collect); self.focus.collect = None
            say("次は20秒、100から7ずつ、頭の中で引き算を続けてください")
            f.update(phase="lead_focus", t=now)
        elif f["phase"] == "lead_focus" and el >= 5.5:
            f.update(phase="focus", t=now); self.focus.collect = []
        elif f["phase"] == "focus" and el >= 20:
            fv = list(self.focus.collect); self.focus.collect = None
            rv = f["rest"]
            self.fcal = None
            if len(rv) < 10 or len(fv) < 10:
                print("FOCUS-CALIB 失敗: 使えた時間が短い (ぼんやり %d / 集中 %d 点)" % (len(rv), len(fv)), flush=True)
                say("止まっていた時間が長くて、データが足りませんでした"); return
            r, fo = float(np.median(rv)), float(np.median(fv))
            sd = float(np.sqrt((np.var(rv) + np.var(fv)) / 2)) + 1e-9
            d = (fo - r) / sd
            print("FOCUS-CALIB ぼんやり %.3f (n=%d) 集中 %.3f (n=%d) 差/ばらつき %.2f" % (r, len(rv), fo, len(fv), d), flush=True)
            if abs(d) < 0.3:
                say("ぼんやりと暗算で、値がほとんど変わりませんでした。もう一度やるなら、ジー、を押してください"); return
            self.focus.set_calib(r, fo)
            c = self.cfg
            c.focus_rest, c.focus_focus, c.focus_d = r, fo, round(d, 2)
            c.save()
            ad = abs(d)
            say("較正できました。%s差は %.1f です。%s" % ("暗算で値が下がるタイプでした。" if d < 0 else "", ad,
                    "はっきり分かれています" if ad >= 1.0 else "少し分かれています" if ad >= 0.5 else "差が小さいので、当たりにくいかもしれません"))

    def _level_view(self) -> None:
        """視点を水平に戻す: いったん真下まで下げ (マイクラは ±90° で止まる)、そこから 90° 上げる。"""
        k = self.cfg.counts_per_deg
        self.md.post_now(0, int(round(120 * k)))
        QtCore.QTimer.singleShot(120, lambda: self.md.post_now(0, -int(round(90 * k))))
        self.pitch = 0.0

    def _update_guide(self) -> None:
        show = self.cfg.overlay and self.state == "send" and self.win_bounds is not None
        if not show:
            if self.guide.isVisible():
                self.guide.hide()
            return
        x, y, w, h = self.win_bounds
        self.guide.move(int(x + w / 2 - FrontGuide.W / 2), int(y + 34))
        now = time.time()
        if self.det is None:
            l1 = "脳波の電極なし"
        elif not self.det.ready:
            l1 = "基準を取っています %d%%" % (100 * self.det.progress())
        elif self.attacking:
            l1 = "噛みしめ: 破壊中"
        else:
            l1 = "噛みしめ x%.1f%s" % (float(max(self.det.ratio[0], self.det.ratio[3])), "" if self.in_game else " (メニュー)")
        l2 = self.flash[0] if now < self.flash[1] else ""
        self.guide.set_state(self.head.yaw, self.head.pitch, [l1, self._focus_line(), l2])
        if not self.guide.isVisible():
            self.guide.show()
            self.guide.pin_on_top()

    def _focus_line(self) -> str:
        if self.dirdec is not None:
            from dir_decoder import KEYNAME
            d = self.dirdec
            if d.paused:
                return "脳波の向き: (止め)"
            return "脳波の向き: %s %s (%.2f)%s" % (d.choice, KEYNAME.get(d.choice, ""), d.p,
                                               " 押下中" if self.dir_held else "")
        if self.focus is None:
            return ""
        f = self.fcal
        if f is not None:
            left = {"lead_rest": 6.5, "rest": 20, "lead_focus": 5.5, "focus": 20}[f["phase"]] - (time.time() - f["t"])
            name = {"lead_rest": "ぼんやり (準備)", "rest": "ぼんやり", "lead_focus": "暗算 (準備)", "focus": "暗算"}[f["phase"]]
            return "較正中: %s あと %d 秒" % (name, max(0, left))
        lv = self.focus.level()
        if not np.isfinite(lv):
            return "集中ゲージ: 較正前 (g)"
        n = int(np.clip(round(lv * 5), 0, 5))
        bar = "■" * n + "□" * (5 - n)
        tail = " 前進中" if self.forward else (" (止め)" if self.focus.frozen else "")
        return "集中 %s%s" % (bar, tail)

    def _draw(self) -> None:
        self._update_guide()
        if not self.hist:
            return
        h = np.array(self.hist)
        now = h[-1, 0]
        self.c_yaw.setData(h[:, 0] - now, h[:, 1])
        self.c_pitch.setData(h[:, 0] - now, h[:, 2] if self.cfg.use_pitch else np.full(len(h), np.nan), connect="finite")
        k = h[:, 0] > now - 5.0
        n = int(k.sum())
        alphas = np.linspace(30, 200, n).astype(int)
        self.trail.setData(h[k, 3], h[k, 4], brush=[pg.mkBrush(245, 158, 11, a) for a in alphas])
        self.dot.setData([self.yaw], [self.pitch])
        msgs = {
            "dry": ("試運転 (マウスは送らない)", "#374151"),
            "off": ("送信 OFF (s で ON)", "#374151"),
            "calib": ("じっとしてください… ずれを測っています", "#92400e"),
            "stale": ("ジャイロが届いていません (muselsl に --gyro を付けて起動)", "#7f1d1d"),
            "wait": ("待機中: マイクラを前面にすると送ります<br>いまの前面: %s" % (self.front or "?"), "#78350f"),
            "send": ("送信中 → %s" % self.front, "#14532d"),
        }
        txt, bg = msgs.get(self.state, ("", "#374151"))
        self.lbl_send.setText("<span style='font-size:18px;'>%s</span>" % txt)
        self.lbl_send.setStyleSheet("background:%s; border-radius:8px; padding:8px;" % bg)
        lr = "右" if self.yaw >= 0 else "左"
        ud = "上" if self.pitch >= 0 else "下"
        c = self.cfg
        if self.det is None:
            eeg = "脳波の電極: なし (噛みしめ・まばたきは使えない)"
        elif not self.det.ready:
            eeg = "筋電・眼電の基準: %d%% (噛みしめずに)" % (100 * self.det.progress())
        else:
            q = "".join("○△✕"[v] for v in self.det.quality)
            eeg = "噛みしめ x%.1f / ON %.1f 倍 (k l)　接触 TP9 AF7 AF8 TP10 = %s<br>まばたき閾値 %.0f µV" % (
                float(max(self.det.ratio[0], self.det.ratio[3])), c.jaw_on, " ".join(q), self.det.blink_thr)
        self.lbl_now.setText(
            "視点: %s %.0f°　%s %.0f°<br>頭の速さ: 左右 %+.0f　上下 %+.0f 度/秒<br>"
            "ずれ: x %+.1f　y %+.1f　z %+.1f 度/秒<br>受信 %.0f Hz　送ったカウント %d<br>%s<br>"
            "噛みしめで破壊 %s (j)　二回まばたきで水平 %s (b)　目印 %s (o)<br>%s<br>%s<br><br>%s" % (
                lr, abs(self.yaw), ud, abs(self.pitch), h[-1, 1], h[-1, 2], *self.bias, self.rate, self.sent_counts,
                eeg, "ON" if c.jaw_attack else "OFF", "ON" if c.blink_level else "OFF", "ON" if c.overlay else "OFF",
                ("ゲーム中" if self.in_game else "メニュー/ゲーム外") + ("・破壊中" if self.attacking else ""),
                "集中で前進 %s (n)　%s　[%s]%s" % (
                    "ON" if c.focus_forward else "OFF", self._focus_line(), self.focus.chans if self.focus else "-",
                    ("　較正の差 %.2f" % c.focus_d) if c.focus_d is not None else ""),
                "<br>".join(self.events)))

    # ------------------------------------------------------------------
    def keyPressEvent(self, ev) -> None:  # noqa: N802
        k = ev.text().lower()
        c = self.cfg
        changed = True
        if k == "[":
            c.lo = max(0.0, c.lo - 5)
        elif k == "]":
            c.lo = min(c.hi - 5, c.lo + 5)
        elif k == "-":
            c.hi = max(c.lo + 5, c.hi - 25)
        elif k in ("=", "+"):
            c.hi = min(600.0, c.hi + 25)
        elif k == ",":
            c.gain = max(0.5, c.gain - 0.5)
        elif k == ".":
            c.gain = min(20.0, c.gain + 0.5)
        elif k == "x":
            c.flip_yaw = not c.flip_yaw
        elif k == "y":
            c.flip_pitch = not c.flip_pitch
        elif k == "p":
            c.use_pitch = not c.use_pitch
        elif k == "j":
            c.jaw_attack = not c.jaw_attack
            if not c.jaw_attack and self.attacking:
                self._attack(False, "破壊 OFF")
        elif k == "b":
            c.blink_level = not c.blink_level
        elif k == "o":
            c.overlay = not c.overlay
        elif k == "n":
            c.focus_forward = not c.focus_forward
        elif k in ("k", "l"):
            c.jaw_on = max(1.5, c.jaw_on + (-0.5 if k == "k" else 0.5))
            c.jaw_off = max(1.2, c.jaw_on * 0.6)
            if self.det:
                self.det.cfg.jaw_on, self.det.cfg.jaw_off = c.jaw_on, c.jaw_off
        else:
            changed = False
            if k == "c":
                self.calib = []; self.calibrating = True
            elif k == "e" and self.det:
                self.det.reset_baseline()
            elif k == "g":
                self.start_focus_calib()
            elif k == "r":
                self.yaw = self.pitch = 0.0
            elif k == "s" and self.send_allowed:
                self.send_on = not self.send_on
            elif k == "f":
                self.showNormal() if self.isFullScreen() else self.showFullScreen()
            elif k == "q":
                self.close()
        if changed:
            c.save(); self._apply_cfg()
            print("設定: 下限 %.0f 上限 %.0f 倍率 %.1f 左右反転 %s 上下 %s 上下反転 %s" % (
                c.lo, c.hi, c.gain, c.flip_yaw, c.use_pitch, c.flip_pitch), flush=True)
        super().keyPressEvent(ev)

    def closeEvent(self, ev) -> None:  # noqa: N802
        for t in self._timers:
            t.stop()
        if self.attacking:
            self._attack(False, "終了")
        if self.forward:
            self._forward(False, "終了")
        if self.dir_held:
            self._dir_key(None)
        self.guide.close()
        super().closeEvent(ev)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lsl-name", default="Muse")
    ap.add_argument("--timeout", type=float, default=15.0)
    ap.add_argument("--send", action="store_true", help="マイクラが前面のときだけマウスの移動量を送る")
    ap.add_argument("--app", default="minecraft|java", help="--game-dir を空にしたとき: 送る相手のアプリ名 (正規表現)")
    ap.add_argument("--game-dir", default=NOHA_GAME_DIR, help="このゲームフォルダで動くマイクラにだけ送る (空 = 名前で判定)")
    ap.add_argument("--tap", choices=["hid", "session"], default="hid")
    ap.add_argument("--yaw-axis", type=int, choices=[0, 1, 2], help="左右に使うジャイロの軸 (0=x 1=y 2=z)。設定に保存")
    ap.add_argument("--pitch-axis", type=int, choices=[0, 1, 2], help="上下に使うジャイロの軸。設定に保存")
    ap.add_argument("--no-eeg", action="store_true", help="噛みしめ・まばたきを使わない (ジャイロだけ)")
    ap.add_argument("--calib-focus-after", type=float, default=None, help="起動のこの秒後に集中ゲージの較正を始める")
    ap.add_argument("--dir-model", default=None, help="direction_cues.py の録音 (data/dir_<日時>) で学習し、脳波で WASD を押す")
    ap.add_argument("--preset", default=None, help="data/presets/<名前>.json の設定・較正・方向の学習を使う (変更もそこに保存)")
    ap.add_argument("--no-dir", action="store_true", help="プリセットに方向の学習があっても使わない")
    ap.add_argument("--snapshot", help="(テスト用) --after 秒後に PNG を保存して終了")
    ap.add_argument("--after", type=float, default=30.0)
    a = ap.parse_args()
    if a.preset:
        global SETTINGS
        SETTINGS = ROOT / "data" / "presets" / ("%s.json" % a.preset)
        if not SETTINGS.exists():
            print("プリセットがありません:", SETTINGS, flush=True); return 1
        pr = json.loads(SETTINGS.read_text(encoding="utf-8"))
        if a.dir_model is None and pr.get("use_dir_model") and pr.get("dir_model") and not a.no_dir:
            a.dir_model = str(ROOT / pr["dir_model"])
        print("プリセット: %s (%s)" % (a.preset, pr.get("person", "")), flush=True)
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    eeg = None
    if not a.no_eeg:
        try:
            eeg = EEGInlet(a.lsl_name)
        except Exception as e:
            print("脳波の電極なしで起動 (噛みしめ・まばたきは使えない):", e, flush=True)
    win = GyroLook(GyroInlet(a.lsl_name, a.timeout), a.send, a.app, a.tap, a.game_dir, eeg, a.dir_model)
    if a.yaw_axis is not None or a.pitch_axis is not None:
        if a.yaw_axis is not None:
            win.cfg.yaw_axis = a.yaw_axis
        if a.pitch_axis is not None:
            win.cfg.pitch_axis = a.pitch_axis
        win.cfg.save()
        print("軸: 左右 = %s, 上下 = %s" % ("xyz"[win.cfg.yaw_axis], "xyz"[win.cfg.pitch_axis]), flush=True)
    import signal as _sig

    def _stop(signum, frame):  # kill (TERM) や Ctrl+C でも、押しっぱなしの左クリックを必ず離す
        if win.attacking:
            win._attack(False, "終了 (signal %d)" % signum)
        if win.forward:
            win._forward(False, "終了 (signal %d)" % signum)
        if win.dir_held:
            win._dir_key(None)
        win.guide.close()
        app.quit()
    _sig.signal(_sig.SIGTERM, _stop)
    _sig.signal(_sig.SIGINT, _stop)
    if a.send and not win.md.trusted():
        print("注意: この起動元にはアクセシビリティの許可がありません。送っても無視されます", flush=True)
    win.show()
    if a.calib_focus_after is not None:
        QtCore.QTimer.singleShot(int(a.calib_focus_after * 1000), win.start_focus_calib)
    if a.snapshot:
        def snap():
            win.grab().save(a.snapshot); print("saved", a.snapshot, flush=True); win.close()
        QtCore.QTimer.singleShot(int(a.after * 1000), snap)
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
