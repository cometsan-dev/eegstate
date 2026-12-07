"""額 (AF7/AF8) で拾えそうな顔・目の動作を声で合図し、そのときの Muse の信号を録る。
どの動作がはっきり見分けられるかを tools/action_analyze.py で比べるための録音。

  python tools/action_cues.py --person wai                 # 本番: 11 動作 × 12 回 = 132 試行、4 ブロック (約 12 分)
  python tools/action_cues.py --person wai --only "視線 左,視線 右,舌 左,休み"   # 動作を絞る
  python tools/action_cues.py --person test --per-class 2 --lsl-name FakeMuse --quick --out-dir <作業用フォルダ>  # 試験

始める前と休憩ごとの確認:
  1. 音の確認 (最初だけ): 声とピッが聞こえたらスペース。聞こえなければ r でもう一度 (画面に出力先の名前と音量が出る)
  2. Muse の確認 (始める前と、ブロックの間の休憩ごと): 受信の速さと 4ch の接触 (○ 良 / △ 不安定 / ✕ 浮いている) を出す。
     届いていない・✕ がある間はスペースで進めない (着け直す)。△ は進めるが、声で知らせる
1 試行の流れ:  ＋ (0.5 秒) → 合図の声と文字 → 3 秒の間に その動作を 1 回 → 「ピッ」→ 休憩 1.5〜2 秒
  どの動作も、頭は動かさない・噛みしめない。動作のあとは目を ＋ に戻す。まばたきは「・」の休憩中に。
  「目を閉じる」だけは、ピッまで閉じたまま。
キー: スペース = 進む / 一時停止 (試行の切れ目で止まる)   r = 音をもう一度   f = 全画面   q = やめる (そこまでのデータは残る)

出力 (実データは data/ と logs/ から出さない):
  data/act_<日時>_<名前>_eeg.csv      wall, TP9, AF7, AF8, TP10, AUX
  data/act_<日時>_<名前>_imu.csv      wall, kind(acc/gyro), x, y, z
  data/act_<日時>_<名前>_events.jsonl 合図・ピッ・ブロック・音と接触の確認 (すべて wall 時刻)。
                                       合図 (cue) には直前 2 秒の接触 q = [TP9, AF7, AF8, TP10] (0 ○ / 1 △ / 2 ✕) が付く
これらは眼電 (EOG)・筋電 (EMG) で、脳波ではない (「目を閉じる」の α だけは脳波)。
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import threading
import time
from collections import deque
from pathlib import Path

import numpy as np
from PyQt6 import QtCore, QtGui, QtWidgets
from scipy import signal

sys.path.insert(0, str(Path(__file__).resolve().parent))
import direction_cues as dc  # noqa: E402  (Recorder・声・ピッを使い回す)
from contact_meter import MARKS, contact_state  # noqa: E402  (接触の判定は contact_meter.py と同じ基準)

ROOT = Path(__file__).resolve().parent.parent
CH4 = ["TP9", "AF7", "AF8", "TP10"]
CH_JA = ["TP9 左耳", "AF7 左額", "AF8 右額", "TP10 右耳"]
# (名前, 画面に出す説明)  名前は声でも読む
ACTIONS = [
    ("休み", "何もしないで ＋ を見る"),
    ("視線 左", "目だけ左を見て、すぐ ＋ に戻す"),
    ("視線 右", "目だけ右を見て、すぐ ＋ に戻す"),
    ("視線 上", "目だけ上を見て、すぐ ＋ に戻す"),
    ("視線 下", "目だけ下を見て、すぐ ＋ に戻す"),
    ("まばたき", "強めに 1 回まばたき"),
    ("左ウインク", "左目だけ閉じて、開ける"),
    ("右ウインク", "右目だけ閉じて、開ける"),
    ("舌 左", "口を閉じたまま、舌先で左の頬の内側を 1 秒押して、戻す"),
    ("舌 右", "口を閉じたまま、舌先で右の頬の内側を 1 秒押して、戻す"),
    ("目を閉じる", "ピッまで目を閉じたまま"),
]
# 眉上げ・眉ひそめ は外した (2026-12-06): 額が動いて Muse のバンドと電極がずれるおそれがある。


class CheckedRecorder(dc.Recorder):
    """direction_cues の Recorder に、受信の速さと接触を調べるための直近の EEG を足したもの。"""

    def __init__(self, name: str, out: Path):
        super().__init__(name, out)
        info = self.inlets["EEG"].info()
        labels = []
        ch = info.desc().child("channels").child("channel")
        for _ in range(info.channel_count()):
            labels.append(ch.child_value("label").strip()); ch = ch.next_sibling()
        self.idx = [labels.index(c) if c in labels else i for i, c in enumerate(CH4)]
        self.fs = float(info.nominal_srate() or 256.0)
        self.buf = np.zeros((0, 4))
        self.rx = deque()                     # (受け取った時刻, サンプル数)
        self._notch = signal.tf2sos(*signal.iirnotch(50.0, 30.0, fs=self.fs))
        self._band = signal.butter(2, (1.0, 45.0), btype="bandpass", fs=self.fs, output="sos")

    def pump(self) -> None:
        now = time.time()
        for typ, inl in self.inlets.items():
            d, ts = inl.pull_chunk(timeout=0.0, max_samples=4096)
            if not d:
                continue
            self.last_rx = now
            self.n[typ] += len(d)
            if typ == "EEG":
                self.f_eeg.writelines("%.6f,%s\n" % (t, ",".join("%.3f" % v for v in row)) for row, t in zip(d, ts))
                a = np.asarray(d, float)[:, self.idx]
                self.buf = np.vstack([self.buf, a])[-int(self.fs * 6):]
                self.rx.append((now, len(d)))
            else:
                k = typ.lower()
                self.f_imu.writelines("%.6f,%s,%.4f,%.4f,%.4f\n" % (t, k, *row[:3]) for row, t in zip(d, ts))
        while self.rx and now - self.rx[0][0] > 10:
            self.rx.popleft()

    def rate(self, sec: float = 3.0) -> float:
        now = time.time()
        return sum(n for t, n in self.rx if now - t <= sec) / sec

    def contact(self, sec: float = 2.0):
        """直近 sec 秒の接触 [(code, 揺れ µV) × 4ch]。データが足りなければ None。"""
        n = int(self.fs * sec)
        if self.buf.shape[0] < n:
            return None
        w = self.buf[-n:]
        filt = signal.sosfiltfilt(self._band, signal.sosfiltfilt(self._notch, w, axis=0), axis=0)
        return [contact_state(w[:, i], filt[:, i], self.fs, robust=True) for i in range(4)]


class ActionWindow(QtWidgets.QWidget):
    def __init__(self, rec: CheckedRecorder, events_path: Path, schedule: list, quick: bool, blocks: int):
        super().__init__()
        self.rec = rec
        self.ev = open(events_path, "w", encoding="utf-8")
        self.schedule = schedule
        self.per_block = max(1, len(schedule) // blocks)
        self.quick = quick
        self.i = 0
        self.phase = "sound"       # sound / check / fix / task / rest / pause / done
        self.t_phase = time.time()
        self.paused = True
        self.rest_s = 1.5
        self.text, self.sub = "音の確認", "声とピッが聞こえたらスペース (聞こえなければ r でもう一度)"
        self.audio_out = "(調べています)" if sys.platform == "win32" else ""
        self.q = None                          # 直近の接触
        self.t_q = 0.0
        self.warned = 0.0
        self.setWindowTitle("Noha — 額の動作の合図 (録音)")
        self.setStyleSheet("background:#000; color:#e5e7eb;")
        self.resize(1100, 700)
        t1 = QtCore.QTimer(self); t1.timeout.connect(self._tick); t1.start(20)
        self._t = t1
        self.log("session_start", n_trials=len(schedule), blocks=blocks, task="actions")
        if sys.platform == "win32":
            def look():
                from win_compat import default_output_name
                self.audio_out = default_output_name() or "(分からない)"
            threading.Thread(target=look, daemon=True).start()
        QtCore.QTimer.singleShot(800, self._sound_prompt)

    def log(self, kind: str, **kw) -> None:
        kw.update(type=kind, wall=time.time())
        self.ev.write(json.dumps(kw, ensure_ascii=False) + "\n"); self.ev.flush()

    def _dur(self, name: str) -> float:
        q = 0.4 if self.quick else 1.0
        return {"fix": 0.5 * q, "task": 3.0 * q}[name]

    # --- 確認 -------------------------------------------------------------
    def _sound_prompt(self) -> None:
        if self.phase != "sound":
            return
        dc.say("音が聞こえたら、スペースを押してください")
        QtCore.QTimer.singleShot(3500, dc.beep)

    def _muse_state(self) -> tuple:
        """(進めてよいか, 理由)。"""
        rate = self.rec.rate()
        if rate < 0.8 * self.rec.fs:
            return False, "Muse のデータが届いていません (%.0f Hz)。Muse stream の窓を確かめる" % rate
        if self.q is None:
            return False, "接触を調べています"
        bad = [CH_JA[i] for i, (c, _) in enumerate(self.q) if c == 2]
        if bad:
            return False, "✕ 浮いている: %s。着け直してください" % "・".join(bad)
        shaky = [CH_JA[i] for i, (c, _) in enumerate(self.q) if c == 1]
        if shaky:
            return True, "△ 不安定: %s (進めるが、できれば押さえ直す)" % "・".join(shaky)
        return True, "4 つとも ○"

    def _log_check(self, where: str) -> None:
        ok, why = self._muse_state()
        self.log("muse_check", where=where, ok=ok, rate=round(self.rec.rate(), 1),
                 q=[c for c, _ in self.q] if self.q else None, sd=[round(s) for _, s in self.q] if self.q else None,
                 note=why)

    def _enter_check(self, first: bool) -> None:
        self.phase = "check" if first else "pause"
        self.paused = True
        self.text = "準備" if first else "休憩"
        self.q = None; self.t_q = 0.0
        dc.say("接触を確かめます。4 つとも、まる か さんかく になったら、スペースを押してください" if first
               else "休憩です。接触を確かめます")

    def _go(self) -> None:
        """確認を通ったら試行に進む。"""
        ok, why = self._muse_state()
        if not ok:
            if time.time() - self.warned > 3:
                self.warned = time.time()
                dc.say("まだ進めません。" + ("着け直してください" if "✕" in why else "データが届いていません"))
            return
        self._log_check("start" if self.i == 0 else "resume")
        if "△" in why:
            dc.say("不安定な電極があります")
        self.paused = False
        self.phase, self.t_phase = "fix", time.time()
        self.text, self.sub = "＋", ""
        self.log("start" if self.i == 0 else "resume", trial=self.i)

    # --- 進行 -------------------------------------------------------------
    def _tick(self) -> None:
        self.rec.pump()
        now = time.time()
        el = now - self.t_phase
        if self.phase in ("check", "pause", "fix") and now - self.t_q > 0.5:
            self.q = self.rec.contact(); self.t_q = now
        if self.phase in ("check", "pause"):
            ok, why = self._muse_state()
            n_blocks = -(-len(self.schedule) // self.per_block)
            head = ("ブロック %d / %d 終わり。" % (self.i // self.per_block, n_blocks)) if self.phase == "pause" else ""
            self.sub = head + why + ("  →  スペースで始める" if ok else "")
        if self.phase == "fix" and el >= self._dur("fix"):
            cls, hint = self.schedule[self.i]
            dc.say(cls)
            q = self.q or []
            self.log("cue", trial=self.i, block=self.i // self.per_block, cls=cls,
                     q=[c for c, _ in q] or None, sd=[round(s) for _, s in q] or None)
            self.phase, self.t_phase = "task", now
            self.text, self.sub = cls, hint
        elif self.phase == "task" and el >= self._dur("task"):
            dc.beep()
            self.log("stop", trial=self.i)
            self.phase, self.t_phase = "rest", now
            self.rest_s = random.uniform(1.5, 2.0) * (0.5 if self.quick else 1.0)
            self.text, self.sub = "・", "まばたきはここで"
        elif self.phase == "rest" and el >= self.rest_s:
            self.i += 1
            if self.i >= len(self.schedule):
                self.phase = "done"; self.text = "おわり"
                self.log("session_end", eeg_n=self.rec.n["EEG"])
                dc.say("おわりです")
                self.sub = "お疲れさまでした (5 秒で閉じます)"
                QtCore.QTimer.singleShot(5000, self.close)
            elif self.i % self.per_block == 0 or self.paused:
                self.log("block_end", block=self.i // self.per_block - 1)
                self._enter_check(first=False)
            else:
                self.phase, self.t_phase = "fix", now
                self.text, self.sub = "＋", ""
        if now - self.rec.last_rx > 1.0 and self.phase in ("fix", "task", "rest"):
            self.sub = "⚠ Muse のデータが届いていません"
        self.update()

    def paintEvent(self, ev) -> None:  # noqa: N802
        p = QtGui.QPainter(self)
        p.fillRect(self.rect(), QtGui.QColor("#000"))
        r = self.rect()
        p.setPen(QtGui.QColor("#ffffff"))
        f = p.font(); f.setPointSize(56 if self.phase in ("sound", "check", "pause") else 80); p.setFont(f)
        p.drawText(r.adjusted(0, -160 if self.phase in ("check", "pause") else 0, 0, 0), QtCore.Qt.AlignmentFlag.AlignCenter, self.text)
        if self.phase == "sound" and self.audio_out:
            f.setPointSize(20); p.setFont(f); p.setPen(QtGui.QColor("#fbbf24"))
            p.drawText(r.adjusted(0, 160, 0, 0), QtCore.Qt.AlignmentFlag.AlignCenter, "音の出力先: " + self.audio_out)
        if self.phase in ("check", "pause"):
            f.setPointSize(26); p.setFont(f)
            colors = ["#22c55e", "#eab308", "#ef4444"]
            w = r.width() // 4
            for i in range(4):
                box = QtCore.QRect(r.left() + i * w, r.center().y() - 60, w, 140)
                if self.q:
                    c, sd = self.q[i]
                    p.setPen(QtGui.QColor(colors[c]))
                    p.drawText(box, QtCore.Qt.AlignmentFlag.AlignCenter, "%s\n%s %d µV" % (CH_JA[i], MARKS[c], sd))
                else:
                    p.setPen(QtGui.QColor("#9ca3af"))
                    p.drawText(box, QtCore.Qt.AlignmentFlag.AlignCenter, "%s\n…" % CH_JA[i])
            f.setPointSize(16); p.setFont(f); p.setPen(QtGui.QColor("#9ca3af"))
            p.drawText(QtCore.QRect(r.left(), r.center().y() + 90, r.width(), 40), QtCore.Qt.AlignmentFlag.AlignCenter,
                       "受信 %.0f Hz (256 が正常)" % self.rec.rate())
        f.setPointSize(22); p.setFont(f); p.setPen(QtGui.QColor("#9ca3af"))
        p.drawText(r.adjusted(20, 0, -20, -60), QtCore.Qt.AlignmentFlag.AlignHCenter | QtCore.Qt.AlignmentFlag.AlignBottom
                   | QtCore.Qt.TextFlag.TextWordWrap, self.sub)
        f.setPointSize(13); p.setFont(f)
        p.drawText(r.adjusted(12, 8, -12, 0), QtCore.Qt.AlignmentFlag.AlignLeft | QtCore.Qt.AlignmentFlag.AlignTop,
                   "試行 %d / %d　受信 EEG %d" % (min(self.i + 1, len(self.schedule)), len(self.schedule), self.rec.n["EEG"]))
        p.drawText(r.adjusted(12, 8, -12, 0), QtCore.Qt.AlignmentFlag.AlignRight | QtCore.Qt.AlignmentFlag.AlignTop,
                   "スペース: 進む/一時停止  r: 音をもう一度  f: 全画面  q: やめる")
        p.end()

    def keyPressEvent(self, ev) -> None:  # noqa: N802
        if ev.isAutoRepeat():
            return
        k = ev.text().upper()
        if ev.key() == QtCore.Qt.Key.Key_Space:
            if self.phase == "sound":
                self.log("sound_ok", output=self.audio_out)
                self._enter_check(first=True)
            elif self.phase in ("check", "pause"):
                self._go()
            elif self.phase in ("fix", "task", "rest"):
                self.paused = True
                self.sub = "この試行のあと一時停止"
        elif k == "R" and self.phase == "sound":
            self._sound_prompt()
        elif k == "F":
            self.showNormal() if self.isFullScreen() else self.showFullScreen()
        elif k == "Q":
            self.close()

    def closeEvent(self, ev) -> None:  # noqa: N802
        self._t.stop()
        self.rec.pump()
        self.log("closed", trial=self.i, eeg_n=self.rec.n["EEG"])
        self.ev.close(); self.rec.close()
        super().closeEvent(ev)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--person", required=True, help="着けている人の名前 (ファイル名と記録に付く。例: wai)")
    ap.add_argument("--lsl-name", default="Muse")
    ap.add_argument("--per-class", type=int, default=12)
    ap.add_argument("--blocks", type=int, default=4)
    ap.add_argument("--only", default="", help="録る動作をカンマ区切りで (例: '視線 左,視線 右,休み')")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--tag", default="", help="ファイル名に付ける印")
    ap.add_argument("--out-dir", default="", help="(試験用) data/ 以外に書く。偽データは data/ に入れない")
    ap.add_argument("--quick", action="store_true", help="(試験用) 時間を短くする")
    ap.add_argument("--autostart", action="store_true",
                    help="(試験用) 音の確認を飛ばし、接触の確認が通りしだい自動で進む")
    ap.add_argument("--mute", action="store_true", help="(試験用) 声と音を出さない")
    a = ap.parse_args()
    dc.MUTE = a.mute
    acts = ACTIONS
    if a.only:
        want = [s.strip() for s in a.only.split(",") if s.strip()]
        names = [n for n, _ in ACTIONS]
        bad = [w for w in want if w not in names]
        if bad:
            print("知らない動作:", bad, " 使える名前:", names); return 2
        acts = [x for x in ACTIONS if x[0] in want]
    rnd = random.Random(a.seed)
    blocks = a.blocks if a.per_class >= a.blocks else 1
    per_block = a.per_class // blocks
    schedule = []
    for _ in range(blocks):
        blk = [c for c in acts for _ in range(per_block)]
        rnd.shuffle(blk); schedule += blk
    stamp = time.strftime("%Y%m%d_%H%M") + "_" + a.person + (("_" + a.tag) if a.tag else "")
    out = (Path(a.out_dir) if a.out_dir else ROOT / "data") / ("act_" + stamp)
    out.parent.mkdir(parents=True, exist_ok=True)
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    rec = CheckedRecorder(a.lsl_name, out)
    win = ActionWindow(rec, Path(str(out) + "_events.jsonl"), schedule, a.quick, blocks)
    win.log("person", person=a.person)
    win.log("actions", names=[n for n, _ in acts])
    win.show()
    print("記録先:", out, "試行数", len(schedule), "(約 %.0f 分)" % (len(schedule) * 5.3 / 60), flush=True)
    if a.autostart:
        def auto():
            if win.phase == "sound":
                win.log("sound_ok", output="(試験: 飛ばした)")
                win._enter_check(first=True)
            elif win.phase in ("check", "pause"):
                win._go()
            elif win.phase == "done":
                win.close(); app.quit()
        tm = QtCore.QTimer(); tm.timeout.connect(auto); tm.start(300)
        win._auto = tm
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
