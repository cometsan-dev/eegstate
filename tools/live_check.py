"""使えそうな動作がリアルタイムで取れているかを確かめる画面。

  python tools/live_check.py --person wai                    # Muse (muselsl stream --acc --gyro が必要)
  python tools/live_check.py --person test --lsl-name FakeMuse   # 偽の Muse で試験

光るパネル (8 つ):
  視線 左 / 視線 右 / 左ウインク / 右ウインク   … 額の眼電 (tools/face_inputs.py)
  首振り 左 / 首振り 右                        … ジャイロ (tools/face_inputs.py)。マイクラでは視点
  噛みしめ / 2回まばたき                       … tools/mc_inputs.py (マイクラの攻撃・水平戻しと同じ検出)
起動したら 2 秒頭を止め、そのあと 8 秒噛みしめない (基準を取る)。

テスト (t キー): 声の合図で 8 動作 + 休み を各 --reps 回 (既定 5、約 5 分)。合図から 3 秒の間に出たものを数え、
  その動作が出たか・ほかに何が出たか (取り違え) を表にする。結果は logs/live_<日時>_<名前>/ に残る。
キー: t テスト開始/中止   c 回数を 0 に   b 基準を取り直す   f 全画面   q 終了
どれも眼電・筋電・頭の動きで、脳波ではない。
"""
from __future__ import annotations

import argparse
import collections
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import pyqtgraph as pg
from PyQt6 import QtCore, QtGui, QtWidgets

sys.path.insert(0, str(Path(__file__).resolve().parent))
import direction_cues as dc  # noqa: E402  (声・ピッ)
from face_inputs import FLICK_DPS, GAZE_UV, NAMES, WINK_UV, FaceDetector, HeadFlick  # noqa: E402
from mc_inputs import DetCfg, Detectors, EEGInlet  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
TILES = ["gaze_L", "gaze_R", "wink_L", "wink_R", "head_L", "head_R", "jaw_down", "double_blink"]
TEST = [("視線 左", "gaze_L", "目だけ左を見て、すぐ戻す"), ("視線 右", "gaze_R", "目だけ右を見て、すぐ戻す"),
        ("左ウインク", "wink_L", "左目だけ閉じて開ける"), ("右ウインク", "wink_R", "右目だけ閉じて開ける"),
        ("首振り 左", "head_L", "頭をさっと左に振って、ゆっくり戻す"), ("首振り 右", "head_R", "頭をさっと右に振って、ゆっくり戻す"),
        ("噛みしめ", "jaw_down", "1 秒ぐっと噛みしめる"), ("2回まばたき", "double_blink", "強めに 2 回まばたき"),
        ("休み", None, "何もしない")]
IGNORE = {"blink", "jaw_up", "baseline_done"}     # 取り違えに数えないもの
CUE_WIN = (0.2, 3.0)
MARK = ["○", "△", "✕"]


class GyroInlet:
    def __init__(self, name: str, timeout: float):
        import pylsl
        if sys.platform == "win32":
            from win_compat import resolve_stream
            s = resolve_stream(name, "GYRO", timeout)
        else:
            s = pylsl.resolve_bypred("name='%s' and type='GYRO'" % name, 1, timeout)
        if not s:
            raise RuntimeError("LSL の GYRO ストリーム (name=%s) が見つかりません。muselsl stream に --gyro を付けて起動" % name)
        self.inlet = pylsl.StreamInlet(s[0], max_chunklen=4)

    def pull(self):
        d, ts = self.inlet.pull_chunk(timeout=0.0, max_samples=1024)
        return (np.asarray(d, dtype=float), np.asarray(ts, dtype=float)) if d else (None, None)


class RawWriter:
    """生の信号を data/live_<日時>_<名前>_eeg.csv / _imu.csv に書く (action_cues.py の録音と同じ形式)。
    検出がうまくいかないときに、あとで原因を調べるため。"""

    def __init__(self, prefix: Path):
        prefix.parent.mkdir(parents=True, exist_ok=True)
        self.prefix = prefix
        self.f_eeg = open(str(prefix) + "_eeg.csv", "w", encoding="utf-8")
        self.f_eeg.write("wall,TP9,AF7,AF8,TP10\n")
        self.f_imu = open(str(prefix) + "_imu.csv", "w", encoding="utf-8")
        self.f_imu.write("wall,kind,x,y,z\n")

    def eeg(self, x: np.ndarray, t: np.ndarray) -> None:
        self.f_eeg.writelines("%.6f,%s\n" % (tt, ",".join("%.3f" % v for v in row)) for row, tt in zip(x, t))

    def gyro(self, g: np.ndarray, t: np.ndarray) -> None:
        self.f_imu.writelines("%.6f,gyro,%.4f,%.4f,%.4f\n" % (tt, *row[:3]) for row, tt in zip(g, t))

    def close(self) -> None:
        self.f_eeg.close(); self.f_imu.close()


def load_preset(person: str) -> dict:
    p = ROOT / "data" / "presets" / ("%s.json" % person)
    try:
        return json.loads(p.read_text(encoding="utf-8")).get("settings", {})
    except Exception:
        return {}


class Tile(QtWidgets.QLabel):
    def __init__(self, title: str):
        super().__init__()
        self.title = title; self.count = 0; self.sub = ""; self.lit_until = 0.0; self.hold = False
        self.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        self.setMinimumHeight(110)
        self.refresh(0.0)

    def fire(self, now: float, sub: str = "") -> None:
        self.count += 1; self.lit_until = now + 0.8; self.sub = sub

    def refresh(self, now: float) -> None:
        on = self.hold or now < self.lit_until
        self.setStyleSheet("border-radius:10px; font-size:20px; color:%s; background:%s;"
                           % ("#000" if on else "#e5e7eb", "#facc15" if on else "#1f2937"))
        self.setText("%s\n%d 回  %s" % (self.title, self.count, self.sub))


class LiveCheck(QtWidgets.QWidget):
    def __init__(self, eeg: EEGInlet, gyro: GyroInlet, person: str, preset: dict, reps: int, out_dir: Path,
                 raw: "RawWriter | None" = None):
        super().__init__()
        self.eeg, self.gyro, self.person, self.reps = eeg, gyro, person, reps
        self.out_dir = out_dir
        self.raw = raw
        self.det = Detectors(eeg.fs, cfg=DetCfg(jaw_on=float(preset.get("jaw_on", 4.0)),
                                                jaw_off=float(preset.get("jaw_off", 2.5))))
        self.face = FaceDetector(eeg.fs)
        self.head = HeadFlick(int(preset.get("yaw_axis", 2)), bool(preset.get("flip_yaw", False)),
                              float(preset.get("lo", 20.0)))
        self.motion_until = 0.0
        self.t_last = time.time()
        self.fired: list = []            # (時刻, 種類, 値)
        self.ev_f = None
        self.test = None
        self.result_text = ""
        n = int(eeg.fs * 6)
        self.h_t = collections.deque(maxlen=n); self.h_af = collections.deque(maxlen=n)
        self.h_jaw = collections.deque(maxlen=600); self.h_yaw = collections.deque(maxlen=600)
        self._build()
        tm = QtCore.QTimer(self); tm.timeout.connect(self._tick); tm.start(20); self._tm = tm

    # ------------------------------------------------------------------
    def _build(self) -> None:
        self.setWindowTitle("Noha — 動作のリアルタイム確認 (%s)" % self.person)
        self.setStyleSheet("background:#0b0f19; color:#e5e7eb;")
        self.resize(1250, 900)
        v = QtWidgets.QVBoxLayout(self)
        self.cue = QtWidgets.QLabel("t でテスト開始")
        self.cue.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        self.cue.setStyleSheet("font-size:40px; font-weight:bold; padding:6px;")
        v.addWidget(self.cue)
        grid = QtWidgets.QGridLayout()
        self.tiles = {}
        for i, k in enumerate(TILES):
            tl = Tile(NAMES[k]); self.tiles[k] = tl
            grid.addWidget(tl, i // 4, i % 4)
        v.addLayout(grid)
        pg.setConfigOptions(antialias=True, background="#0b0f19", foreground="#9ca3af")
        gw = pg.GraphicsLayoutWidget(); v.addWidget(gw, 1)
        p1 = gw.addPlot(row=0, col=0, title="額の眼電 µV (青 AF7 左 / 赤 AF8 右 / 白 右−左)")
        p1.setYRange(-300, 300); p1.showGrid(y=True, alpha=0.2)
        self.c7 = p1.plot(pen=pg.mkPen("#3b82f6", width=1.5)); self.c8 = p1.plot(pen=pg.mkPen("#ef4444", width=1.5))
        self.ch = p1.plot(pen=pg.mkPen("#e5e7eb", width=1))
        for y in (WINK_UV, GAZE_UV, -GAZE_UV):
            p1.addLine(y=y, pen=pg.mkPen("#6b7280", style=QtCore.Qt.PenStyle.DashLine))
        p2 = gw.addPlot(row=1, col=0, title="噛みしめ (耳の筋電、基準の何倍か)")
        p2.setYRange(0, 12); self.cj = p2.plot(pen=pg.mkPen("#f97316", width=2))
        p2.addLine(y=self.det.cfg.jaw_on, pen=pg.mkPen("#6b7280", style=QtCore.Qt.PenStyle.DashLine))
        p3 = gw.addPlot(row=2, col=0, title="首振り (左右の速さ 度/秒、右が +)")
        p3.setYRange(-250, 250); self.cy = p3.plot(pen=pg.mkPen("#22c55e", width=2))
        for y in (FLICK_DPS, -FLICK_DPS):
            p3.addLine(y=y, pen=pg.mkPen("#6b7280", style=QtCore.Qt.PenStyle.DashLine))
        self.status = QtWidgets.QLabel(""); self.status.setStyleSheet("font-size:15px;")
        v.addWidget(self.status)
        self.result = QtWidgets.QLabel(""); self.result.setStyleSheet("font-size:15px; font-family:'MS Gothic','Menlo',monospace;")
        self.result.setWordWrap(True)
        v.addWidget(self.result)

    def _log(self, etype: str, **kw) -> None:
        if self.ev_f is None:
            self.out_dir.mkdir(parents=True, exist_ok=True)
            self.ev_f = open(self.out_dir / "events.jsonl", "a", encoding="utf-8")
            self.ev_f.write(json.dumps({"type": "person", "person": self.person, "wall": time.time()}, ensure_ascii=False) + "\n")
        kw.update(type=etype, wall=time.time())
        self.ev_f.write(json.dumps(kw, ensure_ascii=False) + "\n"); self.ev_f.flush()

    # ------------------------------------------------------------------
    def _on(self, kind: str, val: dict, now: float) -> None:
        if kind == "baseline_done":
            dc.say("準備ができました")
        if kind in IGNORE:
            return
        self.fired.append((now, kind, val))
        if kind in self.tiles:
            sub = ("%s µV" % val.get("af7" if kind == "wink_L" else "af8" if kind == "wink_R" else "rl", "")) if kind[:4] in ("gaze", "wink") \
                else ("%s 度/秒" % val.get("dps", "")) if kind.startswith("head") else ""
            self.tiles[kind].fire(now, sub)
        if self.test is not None:
            self._log("detect", kind=kind, val=val)

    def _tick(self) -> None:
        now = time.time(); dt = now - self.t_last; self.t_last = now
        g, gt = self.gyro.pull()
        if g is not None and self.raw:
            self.raw.gyro(g, gt)
        for k, v in self.head.push(g, now, dt):
            self._on(k, v, now)
        if self.head.moving:
            self.motion_until = now + 0.3
        moving = now < self.motion_until
        x, t = self.eeg.pull()
        if x is not None:
            if self.raw:
                self.raw.eeg(x, t)
            for k, v in self.det.push(x, t, moving=moving):
                self._on(k, v, now)
            if self.det.ready:
                for k, v in self.face.push(x, t, blocked=self.det.jaw or moving):
                    self._on(k, v, now)
            tr = getattr(self.face, "trace", None)
            if tr is not None and len(tr):
                self.h_af.extend(tr.tolist()); self.h_t.extend(t.tolist())
        self.tiles["jaw_down"].hold = self.det.jaw
        self.h_jaw.append(float(max(self.det.ratio[0], self.det.ratio[3])) if self.det.ready else 0.0)
        self.h_yaw.append(self.head.rate)
        for tl in self.tiles.values():
            tl.refresh(now)
        self._test_step(now)
        self._draw()

    def _draw(self) -> None:
        if self.h_af:
            a = np.array(self.h_af); tt = np.array(self.h_t); tt = tt - tt[-1]
            self.c7.setData(tt, a[:, 0]); self.c8.setData(tt, a[:, 1]); self.ch.setData(tt, a[:, 1] - a[:, 0])
        xs = np.arange(-len(self.h_jaw), 0) * 0.02
        self.cj.setData(xs, np.array(self.h_jaw)); self.cy.setData(xs, np.array(self.h_yaw))
        q = "  ".join("%s %s" % (n, MARK[c]) for n, c in zip(["TP9", "AF7", "AF8", "TP10"], self.det.quality))
        base = "基準 %3.0f%% (噛みしめない)" % (100 * self.det.progress()) if not self.det.ready else "基準 OK"
        hb = "頭のずれ 測定中 (頭を止める)" if not self.head.ready else "頭 OK"
        self.status.setText("接触 %s　|　%s　|　%s　|　t テスト  c 回数を 0 に  b 基準を取り直す  f 全画面  q 終了" % (q, base, hb))

    # --- テスト ---------------------------------------------------------
    def start_test(self) -> None:
        if self.test is not None:
            self._finish(partial=True); self.cue.setText("テストを中止しました (結果は下。t でもう一度)"); dc.say("中止します")
            return
        if not (self.det.ready and self.head.ready):
            dc.say("まだ基準を取っています。頭を止めて、噛みしめないでください"); return
        seq = [x for x in TEST for _ in range(self.reps)]
        random.shuffle(seq)
        self.test = {"seq": seq, "i": 0, "phase": "fix", "t": time.time() + 2.0, "res": []}
        self._log("test_start", reps=self.reps, n=len(seq))
        self.cue.setText("テストを始めます"); dc.say("テストを始めます。合図の動作を 1 回してください")

    def _test_step(self, now: float) -> None:
        T = self.test
        if T is None or now < T["t"]:
            return
        name, key, hint = T["seq"][T["i"]] if T["i"] < len(T["seq"]) else (None, None, None)
        if T["phase"] == "fix":
            if name is None:
                return self._finish()
            dc.say(name)
            T.update(phase="task", t=now + CUE_WIN[1], cue=now)
            self.cue.setText("%s　(%d / %d)\n%s" % (name, T["i"] + 1, len(T["seq"]), hint))
            self._log("cue", trial=T["i"], target=name, key=key)
        elif T["phase"] == "task":
            dc.beep()
            got = sorted({k for (tt, k, _) in self.fired if T["cue"] + CUE_WIN[0] <= tt <= T["cue"] + CUE_WIN[1]})
            hit = (key in got) if key else not got
            T["res"].append((name, key, hit, [k for k in got if k != key]))
            self._log("result", trial=T["i"], target=name, got=got, hit=hit)
            self.cue.setText("・　(%s)" % ("○ 取れた" if hit else "✕ " + (" / ".join(NAMES[k] for k in got) or "何も出ない")))
            T.update(phase="fix", t=now + 1.8); T["i"] += 1

    def _finish(self, partial: bool = False) -> None:
        T = self.test; self.test = None
        if not T or not T["res"]:
            return
        lines = (["(途中で終了: %d / %d 試行)" % (len(T["res"]), len(T["seq"]))] if partial else []) + ["動作          取れた   ほかに出たもの"]
        tot_hit = 0
        for name, key, _ in TEST:
            rs = [r for r in T["res"] if r[0] == name]
            if not rs:
                continue
            h = sum(r[2] for r in rs); tot_hit += h
            other = collections.Counter(k for r in rs for k in r[3])
            lines.append("%-10s %2d / %-2d   %s" % (name, h, len(rs), "  ".join("%s %d" % (NAMES[k], n) for k, n in other.most_common()) or "-"))
        lines.append("合計 %d / %d (%.0f%%)" % (tot_hit, len(T["res"]), 100 * tot_hit / max(1, len(T["res"]))))
        text = "\n".join(lines)
        self.result.setText(text); self.cue.setText("テスト終わり (結果は下)")
        self._log("test_end", hits=tot_hit, n=len(T["res"]))
        (self.out_dir / ("summary_%s.txt" % time.strftime("%H%M"))).write_text(
            "着けていた人 %s\n%s\n※ 眼電・筋電・頭の動きで、脳波ではない\n" % (self.person, text), encoding="utf-8")
        print(text, flush=True)
        if not partial:
            dc.say("テストはおわりです")

    def keyPressEvent(self, ev) -> None:  # noqa: N802
        k = ev.text().lower()
        if k == "t":
            self.start_test()
        elif k == "c":
            for tl in self.tiles.values():
                tl.count = 0; tl.sub = ""
        elif k == "b":
            self.det.reset_baseline(); self.head.bias = None; self.head._calib = []
            dc.say("基準を取り直します。頭を止めて、噛みしめないでください")
        elif k == "f":
            self.showNormal() if self.isFullScreen() else self.showFullScreen()
        elif k == "q":
            self.close()

    def closeEvent(self, ev) -> None:  # noqa: N802
        self._tm.stop()
        if self.test is not None:
            self._finish(partial=True)          # 途中で閉じても、そこまでの表を残す
        if self.ev_f:
            self.ev_f.close()
        if self.raw:
            self.raw.close()
        super().closeEvent(ev)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--person", required=True, help="着けている人の名前 (プリセット data/presets/<名前>.json と記録に使う)")
    ap.add_argument("--lsl-name", default="Muse")
    ap.add_argument("--reps", type=int, default=5, help="テストで各動作を何回やるか")
    ap.add_argument("--autotest", action="store_true", help="(試験用) 準備ができたら自動でテストを始め、終わったら閉じる")
    ap.add_argument("--out-dir", default="", help="(試験用) 記録の置き場所")
    ap.add_argument("--mute", action="store_true", help="(試験用) 声と音を出さない")
    ap.add_argument("--no-raw", action="store_true", help="生の信号 (data/live_<日時>_<名前>_*) を記録しない")
    a = ap.parse_args()
    dc.MUTE = a.mute
    preset = load_preset(a.person)
    name = "live_%s_%s" % (time.strftime("%Y%m%d_%H%M"), a.person)
    out = Path(a.out_dir) if a.out_dir else ROOT / "logs" / name
    raw_prefix = (Path(a.out_dir) / name) if a.out_dir else ROOT / "data" / name
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    eeg = EEGInlet(a.lsl_name, timeout=15.0)
    gyro = GyroInlet(a.lsl_name, timeout=5.0)
    raw = None if a.no_raw else RawWriter(raw_prefix)
    win = LiveCheck(eeg, gyro, a.person, preset, a.reps, out, raw)
    win.show()
    print("プリセット:", {k: preset.get(k) for k in ("yaw_axis", "flip_yaw", "lo", "jaw_on", "jaw_off")} if preset else "(無し、既定値)",
          " 記録先:", out, " 生の信号:", ("%s_eeg.csv / _imu.csv" % raw_prefix) if raw else "記録しない", flush=True)
    dc.say("2 秒頭を止めて、そのあと 8 秒噛みしめないでください")
    if a.autotest:
        def auto():
            if win.test is None and not win.result.text() and win.det.ready and win.head.ready:
                win.start_test()
            elif win.test is None and win.result.text():
                win.close(); app.quit()
        tm = QtCore.QTimer(); tm.timeout.connect(auto); tm.start(500); win._auto = tm
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
