"""マイクラを普通に遊びながら、押したキーを教師にして脳波を学び続ける。学べたら、脳波だけでキーを押す。

  python tools/neuro_play.py --person wai                # 学習 (遊ぶだけ)。Muse は自動で接続する
  python tools/neuro_play.py --person wai --ears-only    # 耳の電極だけ (額の眼電が混ざりにくい)
  python tools/neuro_play.py --person wai --fresh        # 前回の学習を引き継がずに最初から

流れ:
  1. 起動すると Muse の LSL ストリームを探し、無ければ muselsl stream を自分で立てて繋がるまで待つ (muse_autostream.py)
  2. 繋がったら 8 秒は噛みしめない (筋電・眼電の基準)
  3. Noha 用のマイクラが前面でゲーム中の間、W A S D Space 左クリック を「本人が押したか」を教師にして、
     0.25 秒ごとに脳波の特徴 (neuro_core.py) で学習器の重みを直し続ける
  4. オーバーレイ (マイクラの窓の左上) に、操作ごとの確率・正解率・偶然の比較・使えるかを出す
  5. F9 で「脳波操作」: 使える (偶然より十分当たる) 操作だけ、脳波で押す。本人が移動キーを押すとそちらが優先

ホットキー (マイクラが前面でも効く): F9 学習 ⇄ 脳波操作 / F10 学習の一時停止・再開 / F7 オーバーレイの表示・非表示
接触が緑 (良) でない電極は、その窓では学習にも推論にも使わない。まばたき・噛みしめ・頭の動きの窓は学習には使うが、「正直」の採点からは外す。
"""
from __future__ import annotations

import argparse
import json
import queue
import sys
import time
from collections import deque
from pathlib import Path
from typing import Optional

import numpy as np
from PyQt6 import QtCore, QtGui, QtWidgets

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
import neuro_core as nc  # noqa: E402
from key_watch import KeyWatch  # noqa: E402
from mc_inputs import DetCfg, Detectors, EEGInlet, Ring  # noqa: E402
from muse_autostream import StreamKeeper  # noqa: E402

if sys.platform == "win32":
    import win_compat as plat  # noqa: E402
    from win_compat import NOHA_GAME_DIR, MouseDelta, Target  # noqa: E402
else:
    import mouse_delta as plat  # noqa: E402
    from mouse_delta import NOHA_GAME_DIR, MouseDelta, Target  # noqa: E402

GYRO_MOVE_DPS = 25.0     # これより速く頭が動いたら「頭」で除外
LABEL_S = 1.0            # 直近この秒数の半分以上押していたら「押している」
VALID_S = 2.0            # 窓の間ずっとゲーム中だったときだけ使う
GATE_NAMES = {"": "", "game": "ゲーム外", "contact": "緑の電極が無い", "jaw": "噛みしめ", "blink": "まばたき",
              "head": "頭の動き", "base": "基準取り中", "pause": "一時停止"}


def say(text: str) -> None:
    try:
        if sys.platform == "win32":
            plat.say(text)
        else:
            import subprocess
            subprocess.Popen(["say", "-v", "Kyoko", text])
    except Exception:
        pass


class GyroIn:
    def __init__(self, name: str):
        import pylsl
        if sys.platform == "win32":
            s = plat.resolve_stream(name, "GYRO", 1.5)
        else:
            s = pylsl.resolve_bypred("name='%s' and type='GYRO'" % name, 1, 1.5)
        if not s:
            raise RuntimeError("GYRO なし")
        self.inlet = pylsl.StreamInlet(s[0], max_chunklen=4)

    def pull(self):
        d, ts = self.inlet.pull_chunk(timeout=0.0, max_samples=1024)
        return (np.asarray(d, dtype=float)[:, :3], np.asarray(ts)) if d else (None, None)


class BedrockTarget:
    """統合版 (Minecraft.Windows.exe) が前面のときだけ対象にする (Windows のみ)。Java 版の起動構成には関係しない。"""
    EXE = "minecraft.windows.exe"

    def check(self) -> tuple:
        title, pid, exe = plat.front_info()
        return exe == self.EXE, (title or exe) + (" (統合版)" if exe == self.EXE else "")

    def window_bounds(self):
        import ctypes
        from ctypes import wintypes
        if not self.check()[0]:
            return None
        u = plat._user32()
        hwnd = u.GetForegroundWindow()
        r = wintypes.RECT()
        if not u.GetWindowRect(hwnd, ctypes.byref(r)):
            return None
        try:
            sc = (u.GetDpiForWindow(hwnd) or 96) / 96.0
        except Exception:
            sc = 1.0
        return int(r.left / sc), int(r.top / sc), int((r.right - r.left) / sc), int((r.bottom - r.top) / sc)


class Session:
    """生データ・出来事・特徴を data/play_<日時>_<名前>_* に書く。"""

    def __init__(self, prefix: Path):
        prefix.parent.mkdir(parents=True, exist_ok=True)
        self.prefix = prefix
        self.f_eeg = open(str(prefix) + "_eeg.csv", "w", encoding="utf-8")
        self.f_eeg.write("wall," + ",".join(nc.CH) + "\n")
        self.f_imu = open(str(prefix) + "_imu.csv", "w", encoding="utf-8")
        self.f_imu.write("wall,kind,x,y,z\n")
        self.f_ev = open(str(prefix) + "_events.jsonl", "w", encoding="utf-8")
        self.rows = []
        self.masks = []

    def eeg(self, x, ts):
        self.f_eeg.writelines("%.6f,%s\n" % (t, ",".join("%.3f" % v for v in r)) for r, t in zip(x, ts))

    def gyro(self, g, ts):
        self.f_imu.writelines("%.6f,gyro,%.4f,%.4f,%.4f\n" % (t, *r) for r, t in zip(g, ts))

    def event(self, kind: str, **kw):
        self.f_ev.write(json.dumps(dict(t=round(time.time(), 3), type=kind, **kw), ensure_ascii=False) + "\n")
        self.f_ev.flush()

    def close(self, actions, feat_names):
        for f in (self.f_eeg, self.f_imu, self.f_ev):
            f.close()
        if self.rows:
            r = self.rows
            np.savez_compressed(str(self.prefix) + "_feat.npz",
                                t=np.array([x[0] for x in r]), X=np.array([x[1] for x in r]),
                                y=np.array([x[2] for x in r]), p=np.array([x[3] for x in r]),
                                gate=np.array([x[4] for x in r]), sent=np.array([x[5] for x in r]),
                                mode=np.array([x[6] for x in r]), mask=np.array(self.masks),
                                actions=np.array(actions), feature_names=np.array(feat_names))


# ----------------------------------------------------------------------------
class StatusView(QtWidgets.QWidget):
    """オーバーレイと操作窓の中身。st (dict) を描くだけ。"""

    W = 520
    GRAPH_H = 74

    def __init__(self, overlay: bool):
        flags = QtCore.Qt.WindowType.Widget
        if overlay:
            flags = (QtCore.Qt.WindowType.Tool | QtCore.Qt.WindowType.FramelessWindowHint
                     | QtCore.Qt.WindowType.WindowStaysOnTopHint | QtCore.Qt.WindowType.WindowDoesNotAcceptFocus
                     | QtCore.Qt.WindowType.WindowTransparentForInput)
        super().__init__(None, flags)
        self.overlay = overlay
        if overlay:
            for a in ("WA_TranslucentBackground", "WA_ShowWithoutActivating"):
                self.setAttribute(getattr(QtCore.Qt.WidgetAttribute, a), True)
        self.st: dict = {}
        self.setFixedSize(self.W, 120)

    def set_state(self, st: dict) -> None:
        self.st = st
        h = 92 + 24 * len(st.get("rows", [])) + self.GRAPH_H + 24
        if self.height() != h:
            self.setFixedSize(self.W, h)
        self.update()

    def paintEvent(self, ev) -> None:  # noqa: N802
        st = self.st
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
        p.setPen(QtCore.Qt.PenStyle.NoPen)
        p.setBrush(QtGui.QColor(10, 12, 16, 170 if self.overlay else 255))
        p.drawRoundedRect(0, 0, self.width(), self.height(), 10, 10)
        f = p.font(); f.setPointSize(11); f.setBold(True); p.setFont(f)
        mode = st.get("mode", "")
        col = {"脳波操作": "#f87171", "学習中": "#4ade80"}.get(mode, "#facc15")
        p.setPen(QtGui.QColor(col))
        p.drawText(QtCore.QRectF(12, 6, 120, 22), mode)
        f.setBold(False); f.setPointSize(9); p.setFont(f)
        p.setPen(QtGui.QColor("#e5e7eb"))
        p.drawText(QtCore.QRectF(110, 8, self.W - 120, 20), st.get("head", ""))
        # 接触
        x = 12
        for name, q in st.get("contact", []):
            p.setPen(QtCore.Qt.PenStyle.NoPen)
            p.setBrush(QtGui.QColor(["#22c55e", "#f59e0b", "#ef4444", "#6b7280"][q]))
            p.drawEllipse(QtCore.QPointF(x + 5, 40), 5, 5)
            p.setPen(QtGui.QColor("#d1d5db"))
            p.drawText(QtCore.QRectF(x + 13, 31, 44, 18), name)
            x += 58
        p.setPen(QtGui.QColor("#fbbf24" if st.get("gate") else "#86efac"))
        p.drawText(QtCore.QRectF(x + 4, 31, self.W - x - 10, 18), st.get("gate_text", ""))
        p.setPen(QtGui.QColor("#9ca3af"))
        p.drawText(QtCore.QRectF(12, 52, self.W - 20, 18), st.get("sub", ""))
        for hx, ht in ((12, "操作"), (78, "本人"), (104, "確率 (線 50% / 70%)"), (234, "正解率  今 / 正直 / 偶然"),
                       (self.W - 80, "使える"), (self.W - 36, "送信")):
            p.drawText(QtCore.QRectF(hx, 70, 140, 18), ht)
        y = 92
        for r in st.get("rows", []):
            p.setPen(QtGui.QColor("#f3f4f6"))
            p.drawText(QtCore.QRectF(12, y, 70, 20), r["label"])
            p.setPen(QtCore.Qt.PenStyle.NoPen)
            p.setBrush(QtGui.QColor("#60a5fa" if r["user"] else "#374151"))
            p.drawRect(QtCore.QRectF(84, y + 4, 12, 12))
            bx, bw = 104, 120
            p.setBrush(QtGui.QColor("#1f2937")); p.drawRect(QtCore.QRectF(bx, y + 4, bw, 12))
            pv = float(np.clip(r["p"], 0, 1)) if np.isfinite(r["p"]) else 0.0
            p.setBrush(QtGui.QColor("#f87171" if r["sent"] else ("#a78bfa" if r["ready"] else "#6b7280")))
            p.drawRect(QtCore.QRectF(bx, y + 4, bw * pv, 12))
            p.setPen(QtGui.QPen(QtGui.QColor("#fde68a"), 1))
            p.drawLine(QtCore.QPointF(bx + bw * 0.7, y + 2), QtCore.QPointF(bx + bw * 0.7, y + 18))
            p.drawLine(QtCore.QPointF(bx + bw * 0.5, y + 2), QtCore.QPointF(bx + bw * 0.5, y + 18))
            p.setPen(QtGui.QColor("#e5e7eb"))
            p.drawText(QtCore.QRectF(bx + bw + 10, y, 210, 20), r["score"])
            p.setPen(QtGui.QColor("#4ade80" if r["ready"] else "#6b7280"))
            p.drawText(QtCore.QRectF(self.W - 72, y, 20, 20), "✓" if r["ready"] else "・")
            p.setPen(QtGui.QColor("#f87171"))
            p.drawText(QtCore.QRectF(self.W - 30, y, 20, 20), "▶" if r["sent"] else "")
            y += 24
        self._graph(p, QtCore.QRectF(12, y + 4, self.W - 24, self.GRAPH_H - 8), st.get("hist", []))
        y += self.GRAPH_H
        p.setPen(QtGui.QColor("#9ca3af"))
        p.drawText(QtCore.QRectF(12, y + 2, self.W - 20, 18), st.get("foot", ""))
        p.end()

    def _graph(self, p, r, hist) -> None:
        """正解率の推移 (全操作の平均)。縦 30〜90%、横は直近 (最大 1 時間)。"""
        p.setPen(QtCore.Qt.PenStyle.NoPen)
        p.setBrush(QtGui.QColor(31, 41, 55, 200))
        p.drawRect(r)
        lo, hi = 0.3, 0.9
        yv = lambda v: r.bottom() - (min(max(v, lo), hi) - lo) / (hi - lo) * r.height()  # noqa: E731
        p.setPen(QtGui.QPen(QtGui.QColor("#6b7280"), 1, QtCore.Qt.PenStyle.DashLine))
        p.drawLine(QtCore.QPointF(r.left(), yv(0.5)), QtCore.QPointF(r.right(), yv(0.5)))
        f = p.font(); f.setPointSize(8); p.setFont(f)
        p.setPen(QtGui.QColor("#9ca3af"))
        p.drawText(QtCore.QRectF(r.left() + 3, yv(0.5) - 14, 120, 14), "50% (でたらめ)")
        if len(hist) >= 2:
            t0, t1 = hist[0][0], max(hist[-1][0], hist[0][0] + 60)
            xv = lambda t: r.left() + (t - t0) / (t1 - t0) * r.width()  # noqa: E731
            for k, col in ((3, "#9ca3af"), (1, "#60a5fa"), (2, "#4ade80")):
                pts = [QtCore.QPointF(xv(h[0]), yv(h[k])) for h in hist if np.isfinite(h[k])]
                if len(pts) >= 2:
                    p.setPen(QtGui.QPen(QtGui.QColor(col), 1.8))
                    p.drawPolyline(QtGui.QPolygonF(pts))
            mins = (hist[-1][0] - hist[0][0]) / 60
            p.setPen(QtGui.QColor("#9ca3af"))
            p.drawText(QtCore.QRectF(r.right() - 90, r.bottom() - 14, 88, 14),
                       QtCore.Qt.AlignmentFlag.AlignRight, "直近 %.0f 分" % mins)
        p.setPen(QtGui.QColor("#60a5fa")); p.drawText(QtCore.QRectF(r.left() + 3, r.top() + 1, 40, 14), "今")
        p.setPen(QtGui.QColor("#4ade80")); p.drawText(QtCore.QRectF(r.left() + 25, r.top() + 1, 40, 14), "正直")
        p.setPen(QtGui.QColor("#9ca3af")); p.drawText(QtCore.QRectF(r.left() + 57, r.top() + 1, 40, 14), "偶然")
        f.setPointSize(9); p.setFont(f)


# ----------------------------------------------------------------------------
class NeuroPlay(QtWidgets.QWidget):
    def __init__(self, a, keeper: StreamKeeper, data_dir: Path, log_dir: Path, stamp: str):
        super().__init__()
        self.a = a
        self.keeper = keeper
        self.actions = [k for k in a.actions.split(",") if k]
        for k in self.actions:
            if k not in nc.ACTION_BY_KEY:
                raise SystemExit("知らない操作: %s (使えるのは %s)" % (k, ",".join(nc.ACTION_BY_KEY)))
        self.chans = ["TP9", "TP10"] if a.ears_only else list(nc.CH)
        self.feat_names = nc.feature_names(self.chans)
        self.model_path = data_dir / "neuro" / ("%s%s.npz" % (a.person, "_ears" if a.ears_only else ""))
        self.data_prefix = data_dir / ("play_%s_%s" % (stamp, a.person))
        self.log_dir = log_dir
        self.learner = nc.OnlineLearner(self.actions, len(self.feat_names))
        self.prev_meta = {}
        if self.model_path.exists() and not a.fresh:
            try:
                self.prev_meta = self.learner.load(self.model_path, time.time(), self.feat_names)
                print("前回の学習を引き継ぎ: %s (記憶 %d 窓)" % (self.model_path, self.learner.m_n), flush=True)
            except Exception as e:
                print("前回の学習を読めないので最初から:", e, flush=True)
                old = self.model_path.with_name(self.model_path.stem + "_old_%s.npz" % stamp)
                self.model_path.rename(old)          # 消さずに残す
                print("前回の学習器は %s に残しました" % old.name, flush=True)
                self.learner = nc.OnlineLearner(self.actions, len(self.feat_names))
        self.learner.start()                  # 裏で重みを直し続ける
        self.planner = nc.KeyPlanner(self.actions)
        self.mode = "learn"          # learn / drive
        self.paused = False
        self.hot: "queue.Queue[str]" = queue.Queue()
        self.kw = KeyWatch(on_hotkey=self.hot.put)
        self.md = MouseDelta() if not a.dry else None
        if a.bedrock:
            self.target = BedrockTarget()
        else:
            self.target = Target(game_dir=a.game_dir) if a.game_dir else Target(game_dir="")
        self.front_ok = False
        self.front_name = ""
        self.in_game = False
        self.sent: set = set()
        self.cfg = DetCfg()
        self._load_preset()
        # 繋がってから作るもの
        self.eeg: Optional[EEGInlet] = None
        self.gyro: Optional[GyroIn] = None
        self.det: Optional[Detectors] = None
        self.fm: Optional[nc.FeatureMaker] = None
        self.ring: Optional[Ring] = None
        self.sess: Optional[Session] = None
        self.last_rx = 0.0
        self.gbias = np.zeros(3)
        self.last_move = -1e9
        self.labels: deque = deque()          # (時刻, ゲーム中, 押しているキーの 0/1)
        self.prev_keys: dict = {}
        self.p = np.full(len(self.actions), np.nan)
        self.y = np.zeros(len(self.actions))
        self.gate = "base"
        self.art = "base"
        self.stop = ""
        self.n_train_today = 0
        self.n_hops = 0
        self.n_gated = {}
        self._t_hop = 0.0
        self._t_front = 0.0
        self._t_save = time.time()
        self._t_ui = 0.0
        self._t_print = 0.0
        self.t_start = time.time()
        self.t_connect = None
        self.bad_now: list = []
        self.bad_count: dict = {}
        self._steps0 = 0
        self._t_steps0 = time.time()
        self._closing = False

        self.overlay = StatusView(overlay=True)
        self.view = StatusView(overlay=False)
        self._build()
        self.timer = QtCore.QTimer(self); self.timer.timeout.connect(self._step); self.timer.start(20)

    def _load_preset(self) -> None:
        name = self.a.preset or self.a.person
        p = ROOT / "data" / "presets" / ("%s.json" % name)
        if p.exists():
            s = json.loads(p.read_text(encoding="utf-8")).get("settings", {})
            self.cfg.jaw_on = float(s.get("jaw_on", self.cfg.jaw_on))
            self.cfg.jaw_off = float(s.get("jaw_off", self.cfg.jaw_off))
            print("プリセット %s: 噛みしめ閾値 %.1f / %.1f" % (name, self.cfg.jaw_on, self.cfg.jaw_off), flush=True)

    def _build(self) -> None:
        self.setWindowTitle("Noha 脳波学習 — %s" % self.a.person)
        lay = QtWidgets.QVBoxLayout(self)
        lay.addWidget(self.view)
        row = QtWidgets.QHBoxLayout()
        for text, fn in (("学習 ⇄ 脳波操作 (F9)", self.toggle_mode), ("一時停止 (F10)", self.toggle_pause),
                         ("オーバーレイ (F7)", self.toggle_overlay), ("保存", self.save), ("終了", self.close)):
            b = QtWidgets.QPushButton(text); b.clicked.connect(fn); row.addWidget(b)
        lay.addLayout(row)
        self.overlay.show()

    # ------------------------------------------------------------------
    def toggle_mode(self) -> None:
        self.mode = "drive" if self.mode == "learn" else "learn"
        self.planner.reset()
        self._apply(set())
        ready = [nc.ACTION_BY_KEY[k].name for i, k in enumerate(self.actions) if self.learner.ready(i)]
        msg = ("脳波操作。使える操作は %s" % ("、".join(ready) if ready else "まだありません")) if self.mode == "drive" else "学習モード"
        say(msg)
        print("MODE", self.mode, msg, flush=True)
        if self.sess:
            self.sess.event("mode", mode=self.mode, ready=ready)

    def toggle_pause(self) -> None:
        self.paused = not self.paused
        say("学習を止めました" if self.paused else "学習を再開")
        if self.sess:
            self.sess.event("pause", paused=self.paused)

    def toggle_overlay(self) -> None:
        self.overlay.setVisible(not self.overlay.isVisible())

    # ------------------------------------------------------------------
    def _connect(self) -> None:
        try:
            self.eeg = EEGInlet(self.a.lsl_name, timeout=3.0)
        except Exception as e:
            print("EEG を開けない:", e, flush=True); self.eeg = None; return
        try:
            self.gyro = GyroIn(self.a.lsl_name)
        except Exception:
            self.gyro = None
            print("ジャイロなし (頭の動きでの除外はしない)", flush=True)
        fs = self.eeg.fs
        self.det = Detectors(fs, notch=self.a.notch, cfg=self.cfg)
        self.fm = nc.FeatureMaker(fs, self.chans, notch=self.a.notch)
        self.ring = Ring(int(fs * 4), 4)
        if self.sess is None:
            self.sess = Session(self.data_prefix)
            self.sess.event("start", person=self.a.person, actions=self.actions, chans=self.chans, fs=fs,
                            model=str(self.model_path), resumed=bool(self.prev_meta))
            print("録音: %s_*" % self.data_prefix, flush=True)
        self.last_rx = time.time()
        self.t_connect = time.time()
        say("ミューズに繋がりました。8秒、噛みしめないでください")

    def _step(self) -> None:
        now = time.time()
        while not self.hot.empty():
            h = self.hot.get()
            {"F9": self.toggle_mode, "F10": self.toggle_pause, "F7": self.toggle_overlay}.get(h, lambda: None)()
        if now - self._t_front >= 0.25:
            self._t_front = now
            try:
                self.front_ok, self.front_name = self.target.check()
            except Exception:
                self.front_ok = False
            self.in_game = bool(self.front_ok and self.md is not None and not self.md.cursor_visible()) \
                if self.md is not None else bool(self.front_ok)
            self._place_overlay()
        keys = self.kw.snapshot()
        kv = np.array([1.0 if keys.get(k) else 0.0 for k in self.actions])
        self.labels.append((now, self.in_game, kv))
        while self.labels and self.labels[0][0] < now - VALID_S - 0.5:
            self.labels.popleft()
        if self.sess and keys != self.prev_keys:
            ch = {k: v for k, v in keys.items() if self.prev_keys.get(k) != v}
            self.sess.event("keys", **ch, in_game=self.in_game)
        self.prev_keys = keys

        if self.eeg is None:
            if self.keeper.connected:
                self._connect()
        else:
            self._pump(now)
        if self.eeg is not None and now - self._t_hop >= nc.HOP_S:
            self._t_hop = now
            self._hop(now)
        if self.mode == "drive" and (not self.in_game or self.eeg is None or now - self.last_rx > 1.0):
            if self.sent:
                self._apply(set())
        if now - self._t_save > 60.0:
            self._t_save = now; self.save(quiet=True)
        if now - self._t_ui >= 0.1:
            self._t_ui = now; self._ui(now)

    def _pump(self, now: float) -> None:
        x, ts = self.eeg.pull()
        if x is not None:
            self.last_rx = now
            self.ring.add(x)
            self.sess.eeg(x, ts)
            for kind, val in self.det.push(x, ts, moving=now - self.last_move < 0.5):
                if kind in ("baseline_done", "jaw_down", "double_blink"):
                    self.sess.event(kind, **val)
                if kind == "baseline_done":
                    print("基準 OK", val, flush=True)
        if self.gyro is not None:
            g, gt = self.gyro.pull()
            if g is not None:
                self.sess.gyro(g, gt)
                w = g - self.gbias
                quiet = np.all(np.abs(w) < GYRO_MOVE_DPS * 0.4, axis=1)
                if quiet.any():
                    self.gbias += 0.02 * (g[quiet].mean(axis=0) - self.gbias)
                if np.abs(w).max() > GYRO_MOVE_DPS:
                    self.last_move = now
        if now - self.last_rx > 10.0 and self.keeper.connected:
            print("10 秒データが来ないので繋ぎ直す", flush=True)
            self.eeg = None

    def _gate(self, now: float) -> str:
        d = self.det
        if not d.ready:
            return "base"
        if d.jaw or float(max(d.ratio[0], d.ratio[3])) > self.cfg.jaw_off:
            return "jaw"
        if any(c in self.chans for c in ("AF7", "AF8")) and d.now - d._last_any < nc.WIN_S + 0.2:
            return "blink"
        if now - self.last_move < nc.WIN_S + 0.2:
            return "head"
        return ""

    def _hop(self, now: float) -> None:
        if self.ring.n < self.ring.cap or now - self.last_rx > 1.0:
            return
        feat = self.fm(self.ring.last(self.ring.cap))
        fmask = self.fm.feature_mask()                 # 緑でない電極の特徴は使わない
        self.bad_now = [c for c, b in zip(self.chans, self.fm.bad) if b]
        for c in self.bad_now:
            self.bad_count[c] = self.bad_count.get(c, 0) + 1
        if not np.all(np.isfinite(feat)):
            return
        lab = [(t, g, k) for t, g, k in self.labels if t >= now - VALID_S]
        valid = bool(lab) and all(g for _, g, _ in lab)
        recent = [k for t, _, k in lab if t >= now - LABEL_S]
        y = (np.mean(recent, axis=0) >= 0.5).astype(float) if recent else np.zeros(len(self.actions))
        art = self._gate(now)                       # まばたき・噛みしめ・頭の動き (正直な採点から外すだけ)
        stop = "game" if not valid else ("pause" if self.paused else ("contact" if not fmask.any() else ""))
        user_any = bool(y.any())
        train = (not stop) and (self.mode == "learn" or user_any)
        self.p = self.learner.observe(now, feat, y, clean=(art == ""), train=train, mask=fmask)   # 推論は毎回
        if train:
            self.n_train_today += 1
        gate = stop or art
        self.y, self.gate, self.art, self.stop = y, gate, art, stop
        self.n_hops += 1
        self.n_gated[gate] = self.n_gated.get(gate, 0) + 1
        # 脳波操作
        want = set(self.sent)
        if self.mode == "drive":
            moving_user = any(self.prev_keys.get(k) for k in ("W", "A", "S", "D", "Space", "LMB"))
            if moving_user or not self.in_game:
                want = set(); self.planner.reset()
            elif art == "":
                allowed = [self.a.force or self.learner.ready(i) for i in range(len(self.actions))]
                want = self.planner.update(self.p, allowed)
            # まばたき・噛みしめ・頭の動きの間は、確率が当てにならないので今の押し方のまま
        else:
            want = set()
        self._apply(want)
        self.sess.masks.append(fmask)
        self.sess.rows.append((now, feat, y, self.p.copy(), gate, [1 if k in self.sent else 0 for k in self.actions],
                               self.mode))

    def _apply(self, want: set) -> None:
        if self.md is None:
            self.sent = set(); return
        if want and not (self.front_ok and self.in_game):
            want = set()
        for k in list(self.sent - want):
            self._send(k, False)
        for k in list(want - self.sent):
            self._send(k, True)
        self.sent = set(want)
        self.kw.set_mask(self.sent)

    def _send(self, k: str, down: bool) -> None:
        act = nc.ACTION_BY_KEY[k]
        try:
            if k == "LMB":
                self.md.button(down)
            else:
                self.md.key(act.mac_code, down)
        except Exception as e:
            print("送れない:", e, flush=True)
        if self.sess:
            self.sess.event("send", key=k, down=down, p=[round(float(v), 3) for v in self.p])
        print("SEND %s %s" % (k, "down" if down else "up"), flush=True)

    # ------------------------------------------------------------------
    def _place_overlay(self) -> None:
        if not self.overlay.isVisible():
            return
        b = None
        try:
            b = self.target.window_bounds()
        except Exception:
            pass
        if b:
            self.overlay.move(b[0] + 12, b[1] + 44)

    def _ui(self, now: float) -> None:
        L = self.learner
        rows = []
        for i, k in enumerate(self.actions):
            s = L.score(i)
            f = lambda v: "--" if not np.isfinite(v) else "%2.0f" % (100 * v)
            sc = "%s / %s / %s%%  押%d" % (f(s["now"]), f(s["acc"]), f(s["null"]), s["pos_now"])
            rows.append({"label": "%s %s" % (nc.ACTION_BY_KEY[k].name, k), "user": bool(self.prev_keys.get(k)),
                         "p": float(self.p[i]) if np.isfinite(self.p[i]) else float("nan"),
                         "ready": L.ready(i), "sent": k in self.sent, "score": sc})
        mode = "脳波操作" if self.mode == "drive" else ("一時停止" if self.paused else "学習中")
        if self.eeg is None:
            head = "Muse: %s" % self.keeper.status
        elif now - self.last_rx > 1.0:
            head = "Muse: データが来ない (%.0f 秒)" % (now - self.last_rx)
        else:
            head = "%s  %s" % (self.a.person, "マイクラ: ゲーム中" if self.in_game else
                                ("マイクラ: メニュー" if self.front_ok else "マイクラが前面でない"))
        lv = getattr(self.fm, "level", None) if self.fm is not None else None    # 学習に使う判定と同じ (緑だけ使う)
        contact = [(c, int(lv[j]) if lv is not None else 3) for j, c in enumerate(self.chans)]
        if self.det is None:
            gtxt = ""
        elif self.stop:
            gtxt = "当てるだけ (学習しない: %s)" % GATE_NAMES.get(self.stop, self.stop)
        elif self.mode == "drive" and not self.y.any():
            gtxt = "当てるだけ (脳波操作中)"
        elif self.art == "base":
            gtxt = "学習中・基準を取っています (噛みしめない) %d%%" % (100 * self.det.progress())
        elif self.art:
            gtxt = "学習中 (%s → 正直の採点からは外す)" % GATE_NAMES.get(self.art, self.art)
        else:
            gtxt = "学習中 (きれいな窓)"
        tot = max(1, self.n_hops)
        clean = self.n_gated.get("", 0) / tot
        bad = self.bad_now
        rate = (L.n_steps - self._steps0) / max(1e-6, now - self._t_steps0)
        self._steps0, self._t_steps0 = L.n_steps, now
        self._rate = rate if not hasattr(self, "_rate") else 0.9 * self._rate + 0.1 * rate
        sub = "重み更新 %d 回 (%.0f/秒) 損失 %.3f  記憶 %.1f 分 (今回 %d 窓)  きれい %.0f%%%s" % (
            L.n_steps, self._rate, L.loss, L.m_n * nc.HOP_S / 60, self.n_train_today, 100 * clean,
            ("  ⚠ %s 緑でない → 学習から除外中" % "/".join(bad)) if bad else "")
        foot = "F9 学習⇄脳波操作   F10 一時停止   F7 表示/非表示"
        st = {"mode": mode, "head": head, "contact": contact, "gate": bool(self.gate), "gate_text": gtxt,
              "sub": sub, "rows": rows, "foot": foot, "hist": list(L.acc_hist)}
        self.overlay.set_state(st)
        self.view.set_state(st)
        if now - self._t_print >= 5.0:
            self._t_print = now
            print("%5.0fs %s | %s | %s | %s" % (now - self.t_start, mode, head, gtxt, "  ".join(
                "%s p%.2f %s%s" % (r["label"].split()[1], r["p"] if np.isfinite(r["p"]) else -1, r["score"].split("  ")[0],
                                   "✓" if r["ready"] else "") for r in rows)), flush=True)

    # ------------------------------------------------------------------
    def save(self, quiet: bool = False) -> None:
        if self.learner.m_n == 0 and not self.prev_meta:
            return
        meta = {"feature_names": self.feat_names, "person": self.a.person, "chans": self.chans,
                "saved": time.strftime("%Y-%m-%d %H:%M"),
                "n_trained_total": int(self.prev_meta.get("n_trained_total", 0)) + self.learner.n_trained,
                "scores": {k: self.learner.score(i) for i, k in enumerate(self.actions)}}
        try:
            self.learner.save(self.model_path, meta)
            if not quiet:
                print("保存:", self.model_path, flush=True)
        except Exception as e:
            print("保存できない:", e, flush=True)

    def summary(self) -> str:
        L = self.learner
        out = ["Noha 脳波学習 %s  %s" % (self.a.person, time.strftime("%Y-%m-%d %H:%M")),
               "録音: %s_*" % self.data_prefix, "学習器: %s" % self.model_path,
               "電極: %s  前回から引き継ぎ: %s" % ("+".join(self.chans), "あり" if self.prev_meta else "なし"),
               "窓: %d (学習に使った %d)  除外の内訳: %s" % (self.n_hops, self.n_train_today, {
                   GATE_NAMES.get(k, k) or "使用": v for k, v in self.n_gated.items()}), "",
               "重み更新 %d 回  損失 %.3f" % (L.n_steps, L.loss),
               "緑でなく除いた窓 (電極ごと): %s" % ({c: "%.0f%%" % (100 * v / max(1, self.n_hops)) for c, v in self.bad_count.items()} or "なし"),
               "操作   今     正直   偶然   押した窓  使える (バランス正解率。でたらめ 50%。今 = 今の重みで学ぶ前に当てた / "
               "正直 = 30 秒以上前の重みで、まばたき・噛みしめ・頭の動きの無い窓だけ)"]
        for i, k in enumerate(self.actions):
            s = L.score(i)
            out.append("%-6s %5s  %5s  %5s  %6d    %s" % (k, "%.0f%%" % (100 * s["now"]) if np.isfinite(s["now"]) else "--",
                                                  "%.0f%%" % (100 * s["acc"]) if np.isfinite(s["acc"]) else "--",
                                                  "%.0f%%" % (100 * s["null"]) if np.isfinite(s["null"]) else "--",
                                                  s["pos"], "✓" if L.ready(i) else ""))
        out += ["", "「偶然」は 3 分前の正解で学んだ同じ学習器。これを十分上回らなければ脳波では当たっていない。",
                "まばたき・噛みしめ・頭の動きの窓は除いてある。本当に脳波かは、別の日にこの学習器で当たるかで確かめる。"]
        return "\n".join(out)

    def closeEvent(self, ev) -> None:  # noqa: N802
        if self._closing:
            return super().closeEvent(ev)
        self._closing = True
        self.timer.stop()
        self._apply(set())
        self.learner.stop()
        self.save()
        self.kw.stop()
        if self.sess:
            self.sess.event("end")
            self.sess.close(self.actions, self.feat_names)
            self.log_dir.mkdir(parents=True, exist_ok=True)
            txt = self.summary()
            (self.log_dir / "summary.txt").write_text(txt, encoding="utf-8")
            print(txt, flush=True)
        self.keeper.stop()
        self.overlay.close()
        super().closeEvent(ev)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--person", required=True, help="着けている人の名前タグ (sato, wai など)。AGENTS.md")
    ap.add_argument("--preset", default=None, help="噛みしめの閾値を読むプリセット (既定は --person と同じ名前)")
    ap.add_argument("--address", default=None, help="Muse のアドレス (自動接続で muselsl に渡す)")
    ap.add_argument("--muse-name", default=None, help="Muse の名前 (Muse-XXXX)。自動接続で muselsl に渡す")
    ap.add_argument("--lsl-name", default="Muse")
    ap.add_argument("--no-autostream", action="store_true", help="muselsl を自分で立てない (別に起動したものを待つ)")
    ap.add_argument("--actions", default="W,S,A,D,Space,LMB", help="学ぶ操作 (W S A D Space LMB から)")
    ap.add_argument("--ears-only", action="store_true", help="耳の電極 (TP9/TP10) だけ使う。学習器は別に保存")
    ap.add_argument("--fresh", action="store_true", help="前回の学習を引き継がない")
    ap.add_argument("--force", action="store_true", help="(試験用) 使える になっていない操作も脳波操作で押す")
    ap.add_argument("--dry", action="store_true", help="キーを一切送らない")
    ap.add_argument("--notch", type=float, default=50.0, help="電源周波数 (東日本 50 / 西日本 60)")
    ap.add_argument("--game-dir", default=NOHA_GAME_DIR, help="このゲームフォルダのマイクラだけを対象にする")
    ap.add_argument("--bedrock", action="store_true", help="統合版 (Minecraft.Windows.exe) を対象にする (Windows)")
    ap.add_argument("--out-dir", default=None, help="(試験用) data/ と logs/ の代わりに書く場所")
    ap.add_argument("--snapshot", help="(試験用) --after 秒後に画面を PNG に保存して終了")
    ap.add_argument("--after", type=float, default=20.0)
    a = ap.parse_args()
    stamp = time.strftime("%Y%m%d_%H%M")
    if a.out_dir:
        data_dir = Path(a.out_dir); log_root = Path(a.out_dir) / "logs"
    else:
        data_dir = ROOT / "data"; log_root = ROOT / "logs"
    log_dir = log_root / ("neuro_%s_%s" % (stamp, a.person))
    log_dir.mkdir(parents=True, exist_ok=True)
    if sys.platform == "win32":
        plat.disable_throttling()
    keeper = StreamKeeper(lsl_name=a.lsl_name, address=a.address, muse_name=a.muse_name,
                          log_path=log_dir / "muselsl.log", auto=not a.no_autostream)
    keeper.start()
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    try:
        win = NeuroPlay(a, keeper, data_dir, log_dir, stamp)
    except BaseException:
        keeper.stop()            # 自分で立てた muselsl を残さない
        raise
    import signal as _sig

    def _stop(signum, frame):     # Ctrl+C でも押しっぱなしのキーを必ず離す
        win.close(); app.quit()
    _sig.signal(_sig.SIGINT, _stop)
    _sig.signal(_sig.SIGTERM, _stop)
    keep = QtCore.QTimer(); keep.timeout.connect(lambda: None); keep.start(200)   # Ctrl+C を拾うため
    win.show()
    if a.snapshot:
        def snap():
            win.grab().save(a.snapshot)
            win.overlay.grab().save(a.snapshot.replace(".png", "_overlay.png"))
            print("saved", a.snapshot, flush=True)
            win.close(); app.quit()
        QtCore.QTimer.singleShot(int(a.after * 1000), snap)
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
