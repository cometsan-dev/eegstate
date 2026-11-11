"""前・後ろ・左・右・休み を声で合図し、そのときの Muse の信号を録る (方向の意図が当たるかの実験用)。

  python tools/direction_cues.py --person sato       # 本番: 各 20 回 = 100 試行、4 ブロック (約 9 分)。名前がファイル名に付く
  python tools/direction_cues.py --per-class 2 --lsl-name FakeMuse --quick   # 試験

1 試行の流れ:  ＋ (0.5 秒) → 合図の声と文字 → 3 秒 その方向へ進むつもり → 「ピッ」で止め → 休憩 1〜1.5 秒
  前/後ろ/左/右: 合図を聞いたらそのキー (W/S/A/D) を押したまま、その方向に進むつもりになる。ピッで離す
  休み         : キーは押さず、何も考えずに ＋ を見る
  どの合図でも、目は画面中央の ＋ から動かさない・頭は動かさない・噛みしめない。まばたきは休憩の間に
キー: スペース = 始める / 一時停止 (試行の切れ目で止まる)   f = 全画面   q = やめる (そこまでのデータは残る)

出力 (data/ と logs/ から出さない):
  data/dir_<日時>_<名前>_eeg.csv      wall, TP9, AF7, AF8, TP10, AUX      (wall = muselsl の時刻 = time.time())
  data/dir_<日時>_<名前>_imu.csv      wall, kind(acc/gyro), x, y, z
  data/dir_<日時>_<名前>_events.jsonl 合図・止め・キーの押し離し・ブロック (すべて wall 時刻)
"""
from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
import time
from pathlib import Path

from PyQt6 import QtCore, QtGui, QtWidgets

ROOT = Path(__file__).resolve().parent.parent
CLASSES = [("前", "W"), ("後ろ", "S"), ("左", "A"), ("右", "D"), ("休み", "")]
KEYS = {"W", "A", "S", "D"}
MUTE = False


def say(text: str) -> None:
    if MUTE:
        return
    if sys.platform == "win32":
        from win_compat import say as _say
        _say(text)
        return
    try:
        subprocess.Popen(["say", "-v", "Kyoko", text])
    except Exception:
        pass


def beep() -> None:
    if MUTE:
        return
    if sys.platform == "win32":
        from win_compat import beep as _beep
        _beep()
        return
    try:
        subprocess.Popen(["afplay", "/System/Library/Sounds/Tink.aiff"])
    except Exception:
        pass


class Recorder:
    """LSL の EEG / ACC / GYRO を受けて、CSV に書き続ける。"""

    def __init__(self, name: str, out: Path):
        import pylsl
        self.inlets = {}
        for typ, t in (("EEG", 15.0), ("ACC", 3.0), ("GYRO", 3.0)):
            if sys.platform == "win32":        # muselsl と BlueMuse の両方を探す (tools/win_compat.py)
                from win_compat import resolve_stream
                s = resolve_stream(name, typ, t)
            else:
                s = pylsl.resolve_bypred("name='%s' and type='%s'" % (name, typ), 1, t)
            if s:
                self.inlets[typ] = pylsl.StreamInlet(s[0], max_chunklen=12)
            elif typ == "EEG":
                raise RuntimeError("LSL の EEG ストリーム (name=%s) が見つかりません" % name)
        info = self.inlets["EEG"].info()
        labels = []
        ch = info.desc().child("channels").child("channel")
        for _ in range(info.channel_count()):
            labels.append(ch.child_value("label").strip() or "ch%d" % len(labels)); ch = ch.next_sibling()
        self.f_eeg = open(str(out) + "_eeg.csv", "w", encoding="utf-8")
        self.f_eeg.write("wall," + ",".join(labels) + "\n")
        self.f_imu = open(str(out) + "_imu.csv", "w", encoding="utf-8")
        self.f_imu.write("wall,kind,x,y,z\n")
        self.n = {"EEG": 0, "ACC": 0, "GYRO": 0}
        self.last_rx = time.time()

    def pump(self) -> None:
        for typ, inl in self.inlets.items():
            d, ts = inl.pull_chunk(timeout=0.0, max_samples=4096)
            if not d:
                continue
            self.last_rx = time.time()
            self.n[typ] += len(d)
            if typ == "EEG":
                self.f_eeg.writelines("%.6f,%s\n" % (t, ",".join("%.3f" % v for v in row)) for row, t in zip(d, ts))
            else:
                k = typ.lower()
                self.f_imu.writelines("%.6f,%s,%.4f,%.4f,%.4f\n" % (t, k, *row[:3]) for row, t in zip(d, ts))

    def close(self) -> None:
        self.f_eeg.close(); self.f_imu.close()


class CueWindow(QtWidgets.QWidget):
    def __init__(self, rec: Recorder, events_path: Path, schedule: list, quick: bool, blocks: int):
        super().__init__()
        self.rec = rec
        self.ev = open(events_path, "w", encoding="utf-8")
        self.schedule = schedule
        self.per_block = max(1, len(schedule) // blocks)
        self.quick = quick
        self.i = 0
        self.phase = "ready"       # ready / fix / task / rest / pause / done
        self.t_phase = time.time()
        self.paused = True
        self.rest_s = 1.2
        self.text, self.sub = "スペースで始める", ""
        self.held = set()
        self.setWindowTitle("Noha — 方向の合図 (録音)")
        self.setStyleSheet("background:#000; color:#e5e7eb;")
        self.resize(1100, 700)
        t1 = QtCore.QTimer(self); t1.timeout.connect(self._tick); t1.start(20)
        self._t = t1
        self.log("session_start", n_trials=len(schedule), blocks=blocks, eeg_n=0)

    def log(self, kind: str, **kw) -> None:
        kw.update(type=kind, wall=time.time())
        self.ev.write(json.dumps(kw, ensure_ascii=False) + "\n"); self.ev.flush()

    # ------------------------------------------------------------------
    def _dur(self, name: str) -> float:
        q = 0.4 if self.quick else 1.0
        return {"fix": 0.5 * q, "task": 3.0 * q}[name]

    def _tick(self) -> None:
        self.rec.pump()
        now = time.time()
        el = now - self.t_phase
        if self.phase == "fix" and el >= self._dur("fix"):
            cls, key = self.schedule[self.i]
            say(cls)
            self.log("cue", trial=self.i, block=self.i // self.per_block, cls=cls, key=key)
            self.phase, self.t_phase = "task", now
            self.text, self.sub = cls, ("%s を押したまま" % key) if key else "何も考えない"
        elif self.phase == "task" and el >= self._dur("task"):
            beep()
            self.log("stop", trial=self.i)
            self.phase, self.t_phase = "rest", now
            self.rest_s = random.uniform(1.0, 1.5) * (0.5 if self.quick else 1.0)
            self.text, self.sub = "・", "まばたきはここで"
        elif self.phase == "rest" and el >= self.rest_s:
            self.i += 1
            if self.i >= len(self.schedule):
                self.phase = "done"; self.text, self.sub = "おわり", "お疲れさまでした (q で閉じる)"
                self.log("session_end", eeg_n=self.rec.n["EEG"])
                say("おわりです")
                self.sub = "お疲れさまでした (5 秒で閉じます)"
                QtCore.QTimer.singleShot(5000, self.close)
            elif self.i % self.per_block == 0 or self.paused:
                self.phase = "pause"; self.paused = True
                self.log("block_end", block=self.i // self.per_block - 1)
                self.text = "休憩"
                self.sub = "ブロック %d / %d 終わり。スペースで続ける" % (self.i // self.per_block,
                                                                     -(-len(self.schedule) // self.per_block))
                say("休憩です")
            else:
                self.phase, self.t_phase = "fix", now
                self.text, self.sub = "＋", ""
        if now - self.rec.last_rx > 1.0 and self.phase in ("fix", "task", "rest"):
            self.sub = "⚠ Muse のデータが届いていません"
        self.update()

    def paintEvent(self, ev) -> None:  # noqa: N802
        p = QtGui.QPainter(self)
        p.fillRect(self.rect(), QtGui.QColor("#000"))
        p.setPen(QtGui.QColor("#ffffff"))
        f = p.font(); f.setPointSize(96 if self.text not in ("スペースで始める",) else 40); p.setFont(f)
        r = self.rect()
        p.drawText(r, QtCore.Qt.AlignmentFlag.AlignCenter, self.text)
        f.setPointSize(20); p.setFont(f); p.setPen(QtGui.QColor("#9ca3af"))
        p.drawText(r.adjusted(0, 0, 0, -60), QtCore.Qt.AlignmentFlag.AlignHCenter | QtCore.Qt.AlignmentFlag.AlignBottom, self.sub)
        f.setPointSize(13); p.setFont(f)
        p.drawText(r.adjusted(12, 8, -12, 0), QtCore.Qt.AlignmentFlag.AlignLeft | QtCore.Qt.AlignmentFlag.AlignTop,
                   "試行 %d / %d　受信 EEG %d   押下中 %s" % (min(self.i + 1, len(self.schedule)), len(self.schedule),
                                                       self.rec.n["EEG"], "".join(sorted(self.held)) or "-"))
        p.drawText(r.adjusted(12, 8, -12, 0), QtCore.Qt.AlignmentFlag.AlignRight | QtCore.Qt.AlignmentFlag.AlignTop,
                   "スペース: 始める/一時停止  f: 全画面  q: やめる")
        p.end()

    def keyPressEvent(self, ev) -> None:  # noqa: N802
        if ev.isAutoRepeat():
            return
        k = ev.text().upper()
        if k in KEYS:
            self.held.add(k); self.log("key_down", key=k, trial=self.i, phase=self.phase)
        elif ev.key() == QtCore.Qt.Key.Key_Space:
            if self.phase in ("ready", "pause"):
                self.paused = False
                self.phase, self.t_phase = "fix", time.time()
                self.text, self.sub = "＋", ""
                self.log("start" if self.i == 0 else "resume", trial=self.i)
            elif self.phase in ("fix", "task", "rest"):
                self.paused = True          # 今の試行が終わったら止まる
                self.sub = "この試行のあと一時停止"
        elif k == "F":
            self.showNormal() if self.isFullScreen() else self.showFullScreen()
        elif k == "Q":
            self.close()

    def keyReleaseEvent(self, ev) -> None:  # noqa: N802
        if ev.isAutoRepeat():
            return
        k = ev.text().upper()
        if k in KEYS:
            self.held.discard(k); self.log("key_up", key=k, trial=self.i, phase=self.phase)

    def closeEvent(self, ev) -> None:  # noqa: N802
        self._t.stop()
        self.rec.pump()
        self.log("closed", trial=self.i, eeg_n=self.rec.n["EEG"])
        self.ev.close(); self.rec.close()
        super().closeEvent(ev)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lsl-name", default="Muse")
    ap.add_argument("--per-class", type=int, default=20)
    ap.add_argument("--blocks", type=int, default=4)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--quick", action="store_true", help="(試験用) 時間を短くする")
    ap.add_argument("--person", default="", help="着けている人の名前 (ファイル名と記録に付く。例: sato)")
    ap.add_argument("--tag", default="", help="ファイル名に付ける印")
    ap.add_argument("--autostart", action="store_true", help="(試験用) スペースを押さずに始め、休憩も飛ばす")
    ap.add_argument("--mute", action="store_true", help="(試験用) 声と音を出さない")
    a = ap.parse_args()
    global MUTE
    MUTE = a.mute
    rnd = random.Random(a.seed)
    # ブロックごとに各クラスを同じ数ずつ入れて混ぜる (前半と後半で偏らないように)
    per_block = max(1, a.per_class // a.blocks) if a.per_class >= a.blocks else a.per_class
    blocks = a.blocks if a.per_class >= a.blocks else 1
    schedule = []
    for _ in range(blocks):
        blk = [c for c in CLASSES for _ in range(per_block)]
        rnd.shuffle(blk); schedule += blk
    stamp = time.strftime("%Y%m%d_%H%M") + (("_" + a.person) if a.person else "") + (("_" + a.tag) if a.tag else "")
    out = ROOT / "data" / ("dir_" + stamp)
    out.parent.mkdir(parents=True, exist_ok=True)
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    rec = Recorder(a.lsl_name, out)
    win = CueWindow(rec, Path(str(out) + "_events.jsonl"), schedule, a.quick, blocks)
    win.log("person", person=a.person or "(未記入)")
    win.show()
    print("記録先:", out, "試行数", len(schedule), flush=True)
    if a.autostart:
        def go():
            win.paused = False
            win.phase, win.t_phase = "fix", time.time()
            win.log("start", trial=0)
        QtCore.QTimer.singleShot(500, go)

        def unpause():
            if win.phase == "pause":
                win.paused = False; win.phase, win.t_phase = "fix", time.time()
            if win.phase == "done":
                win.close(); app.quit()
        tm = QtCore.QTimer(); tm.timeout.connect(unpause); tm.start(300)
        win._auto = tm
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
