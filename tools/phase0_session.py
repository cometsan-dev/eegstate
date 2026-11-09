"""Phase 0 (HANDOFF §4-4〜4-6) を 1 コマンドで回す補助スクリプト。

eegstate 本体 (検出ロジック) には触れず、外から subprocess で呼ぶだけ。
macOS の `say` で指示を読み上げ、指示の時刻とイベントの時刻 (どちらも time.time())
を突き合わせて、検出遅延・ヒット数・誤検出数を出す。

使い方 (プロジェクト直下で、venv を有効にして):
  python tools/phase0_session.py g4g6      --notch 50            # §4-4 目閉じ/噛みしめ/まばたき/60秒静止
  python tools/phase0_session.py record    --notch 50            # §4-5 120 秒録音 + notes.md
  python tools/phase0_session.py calibrate --notch 50            # §4-6 calibrate の指示を読み上げ
  python tools/phase0_session.py analyze   logs/session_g4g6_YYYYmmdd_HHMM   # 後から再集計

テスト: --source sim --mute --logs-dir <tmp> --data-dir <tmp>
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent
VOICE = "Kyoko"
BEEP = "/System/Library/Sounds/Tink.aiff"

# ----------------------------------------------------------------------------
# スケジュール: (開始オフセット秒, キュー名, 読み上げ文)
# ----------------------------------------------------------------------------
G4G6 = [
    (0, "intro", "最初の30秒は、目を開けて、一点をぼんやり見て、動かないでください"),
    (30, "close1", "目を閉じてください"),
    (38, "open1", "開けてください"),
    (50, "close2", "目を閉じてください"),
    (58, "open2", "開けてください"),
    (70, "close3", "目を閉じてください"),
    (78, "open3", "開けてください"),
    (88, "jaw_intro", "次は噛みしめです。合図で1秒、ぐっと噛みしめてください"),
    (95, "jaw1", "噛んで"),
    (100, "jaw2", "噛んで"),
    (105, "jaw3", "噛んで"),
    (110, "jaw4", "噛んで"),
    (115, "jaw5", "噛んで"),
    (122, "blink_intro", "次はまばたきです。合図で1回、意識してまばたき"),
    (129, "blink1", "まばたき"),
    (133, "blink2", "まばたき"),
    (137, "blink3", "まばたき"),
    (141, "blink4", "まばたき"),
    (145, "blink5", "まばたき"),
    (150, "dbl_intro", "次は、素早く2回まばたき"),
    (156, "dbl1", "2回"),
    (161, "dbl2", "2回"),
    (166, "dbl3", "2回"),
    (172, "quiet_start", "最後に60秒、普通に座っていてください。スマホを見ていても大丈夫です"),
    (240, "quiet_end", "終わりです。お疲れさまでした"),
]

# HANDOFF §4-5: 0-40 開眼安静 / 40-60 閉眼 / 60-90 開眼安静 / 90-100 噛みしめ 3 回 / 100-120 まばたき 5 回
RECORD = [
    (0, "rest_open", "録音を始めます。40秒間、目を開けて、一点をぼんやり見てください"),
    (40, "eyes_closed", "目を閉じてください"),
    (60, "rest_open2", "開けてください。そのまま30秒、ぼんやり見ます"),
    (88, "jaw_intro", "次は噛みしめ3回。合図で噛んでください"),
    (91, "jaw1", "噛んで"),
    (94, "jaw2", "噛んで"),
    (97, "jaw3", "噛んで"),
    (99.5, "blink_intro", "次はまばたき5回"),
    (102, "blink1", "まばたき"),
    (105, "blink2", "まばたき"),
    (108, "blink3", "まばたき"),
    (111, "blink4", "まばたき"),
    (114, "blink5", "まばたき"),
    (120, "end", "録音終わりです"),
]

# eegstate calibrate の SEGMENTS 名 → 読み上げ文
CALIB_SPEECH = {
    "rest_open": "目を開けて楽にしてください。一点をぼんやり見ます",
    "eyes_closed": "目を閉じてください。次の声がかかるまで閉じたままです",
    "relax": "目を開けて、ゆっくり深呼吸。何も考えないでください",
    "focus": "暗算です。1000から7を引き続けてください。声には出さずに",
    "blinks": "ピッという音に合わせて、1回まばたき",
    "jaw": "ピッという音に合わせて、1回噛みしめ",
}

# sim で動作確認するときの、キュー → シミュレータ操作
SIM_ACTION = {"close": "eyes_on", "open": "eyes_off", "jaw": "jaw", "blink": "blink", "dbl": "double_blink"}
MUTE_SPEECH_S = 1.0  # --mute 時に読み上げの代わりに待つ秒 (sim テストで読み上げ時間を模擬)
REACT_S = 0.5        # 読み上げ終了から体が動くまでの反応時間の想定
SIM_REACT_S = MUTE_SPEECH_S + REACT_S  # sim の操作は「読み上げ + 反応」の後に入れる


def stamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M")


def speak(text: str, mute: bool, block: bool = True) -> Optional[subprocess.Popen]:
    if mute:
        if block:
            time.sleep(MUTE_SPEECH_S)
        return None
    p = subprocess.Popen(["say", "-v", VOICE, text])
    if block:
        p.wait()
    return p


def beep(mute: bool) -> None:
    if not mute:
        subprocess.Popen(["afplay", BEEP])


class LineTee(threading.Thread):
    """子プロセスの stdout を読み、1 行ごとに壁時計時刻を付けて保存しつつ画面にも出す。
    \\r 区切り (残り n 秒 表示) も 1 行として扱う。"""

    def __init__(self, proc: subprocess.Popen, out_path: Path, on_line=None):
        super().__init__(daemon=True)
        self.proc = proc
        self.out = out_path.open("w", encoding="utf-8")
        self.on_line = on_line

    def run(self) -> None:
        buf = b""
        assert self.proc.stdout is not None
        while True:
            ch = self.proc.stdout.read(1)
            if not ch:
                break
            if ch in (b"\n", b"\r"):
                self._emit(buf)
                buf = b""
            else:
                buf += ch
        if buf:
            self._emit(buf)
        self.out.close()

    def _emit(self, raw: bytes) -> None:
        line = raw.decode("utf-8", errors="replace")
        if not line.strip():
            return
        now = time.time()
        self.out.write("%.3f\t%s\n" % (now, line))
        self.out.flush()
        if "残り" not in line:  # カウントダウンは画面に出さない (ログには残る)
            print(line, flush=True)
        if self.on_line:
            self.on_line(now, line)


def run_schedule(schedule, cue_path: Path, mute: bool) -> None:
    t0 = time.time()
    with cue_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"cue": "_t0", "wall": t0}) + "\n")
        for off, name, text in schedule:
            wait = t0 + off - time.time()
            if wait > 0:
                time.sleep(wait)
            start = time.time()
            speak(text, mute)
            end = time.time()
            f.write(json.dumps({"cue": name, "offset": off, "wall": start, "wall_end": end, "text": text},
                               ensure_ascii=False) + "\n")
            f.flush()
            print("%6.1fs  [cue] %-12s %s" % (start - t0, name, text), flush=True)


def sim_script_for(schedule) -> str:
    parts = []
    for off, name, _ in schedule:
        key = re.sub(r"\d+$", "", name)
        if key in SIM_ACTION and name != key:
            parts.append("%.1f:%s" % (off + SIM_REACT_S, SIM_ACTION[key]))
    return ",".join(parts)


def common_eeg_args(a) -> List[str]:
    out = ["--source", a.source, "--notch", str(a.notch), "--lsl-timeout", str(a.lsl_timeout)]
    if a.lsl_name:
        out += ["--lsl-name", a.lsl_name]
    return out


def wait_for(flag: threading.Event, proc: subprocess.Popen, timeout: float, what: str) -> None:
    t_end = time.time() + timeout
    while not flag.is_set():
        if proc.poll() is not None:
            sys.exit("%s が開始前に終了しました (終了コード %s)。ログを確認してください。" % (what, proc.returncode))
        if time.time() > t_end:
            proc.terminate()
            sys.exit("%s が %.0f 秒以内に始まりませんでした。" % (what, timeout))
        time.sleep(0.05)


# ----------------------------------------------------------------------------
# g4g6
# ----------------------------------------------------------------------------
def cmd_g4g6(a) -> int:
    logs = Path(a.logs_dir); logs.mkdir(parents=True, exist_ok=True)
    tag = a.tag or stamp()
    sdir = logs / ("session_g4g6_%s" % tag); sdir.mkdir(parents=True, exist_ok=True)
    events = logs / ("events_%s.jsonl" % tag)
    duration = G4G6[-1][0] + 8
    cmd = [sys.executable, "-u", "-m", "eegstate", "monitor", *common_eeg_args(a),
           "--interval", "1", "--duration", str(duration), "--events-log", str(events)]
    if a.calib:
        cmd += ["--calib", a.calib]
    if a.source == "sim":
        cmd += ["--sim-script", sim_script_for(G4G6)]
    (sdir / "meta.json").write_text(json.dumps({"mode": "g4g6", "cmd": cmd, "events": str(events),
                                                "started": datetime.now().isoformat(timespec="seconds")},
                                               ensure_ascii=False, indent=1), encoding="utf-8")
    print("monitor 起動: %s" % " ".join(cmd), flush=True)
    started = threading.Event()
    proc = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    tee = LineTee(proc, sdir / "monitor.tsv", on_line=lambda t, l: started.set() if l.startswith("時刻") else None)
    tee.start()
    wait_for(started, proc, a.lsl_timeout + 10, "monitor")
    run_schedule(G4G6, sdir / "cues.jsonl", a.mute)
    proc.wait()
    tee.join(timeout=5)
    report = analyze(sdir, events)
    (sdir / "analysis.txt").write_text(report, encoding="utf-8")
    print("\n" + report)
    print("保存先: %s" % sdir)
    return 0


# ----------------------------------------------------------------------------
# 集計
# ----------------------------------------------------------------------------
STATUS_RE = re.compile(
    r"^\s*([\d.]+)s\s+(\S+)\s+.*?(開|閉)\s+(噛|－)\s+\[(.*?)\]\s+"
    r"([+-]?(?:\d+\.\d+|nan))\s+([+-]?(?:\d+\.\d+|nan))\s+([+-]?(?:\d+\.\d+|nan))\s+(\S+)\s+(\d+)%")


def load_jsonl(p: Path) -> List[dict]:
    if not p.exists():
        return []
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def load_status(p: Path) -> List[dict]:
    rows = []
    if not p.exists():
        return rows
    for line in p.read_text(encoding="utf-8").splitlines():
        wall, _, text = line.partition("\t")
        m = STATUS_RE.match(text)
        if not m:
            continue
        rows.append({"wall": float(wall), "el": float(m.group(1)), "state": m.group(2), "eyes": m.group(3),
                     "jaw": m.group(4), "q": m.group(5).split(), "eng_z": float(m.group(6)),
                     "alpha_z": float(m.group(7)), "theta_z": float(m.group(8)), "bl": int(m.group(10))})
    return rows


def _mean(v: List[float]) -> float:
    v = [x for x in v if x == x]
    return sum(v) / len(v) if v else float("nan")


def analyze(sdir: Path, events_path: Optional[Path] = None) -> str:
    if events_path is None:
        meta = json.loads((sdir / "meta.json").read_text(encoding="utf-8"))
        events_path = Path(meta["events"])
        if not events_path.is_absolute():
            events_path = ROOT / events_path
    cues = {c["cue"]: c for c in load_jsonl(sdir / "cues.jsonl")}
    t0 = cues.get("_t0", {}).get("wall")
    evs = [e for e in load_jsonl(events_path) if t0 is None or e["wall"] >= t0 - 30]
    status = load_status(sdir / "monitor.tsv")
    used = set()
    out: List[str] = []

    def first(name: str, lo: float, hi: float) -> Optional[dict]:
        for i, e in enumerate(evs):
            if e["event"] == name and lo <= e["wall"] <= hi:
                used.add(i)
                return e
        return None

    def mark_all(names, lo, hi) -> int:
        n = 0
        for i, e in enumerate(evs):
            if e["event"] in names and lo <= e["wall"] <= hi:
                used.add(i); n += 1
        return n

    def alpha_between(lo: float, hi: float) -> float:
        return _mean([r["alpha_z"] for r in status if lo <= r["wall"] <= hi])

    # ベースライン
    bl_done = next((r["wall"] for r in status if r["bl"] >= 100), None)
    if t0 and bl_done:
        out.append("ベースライン完了: キュー開始から %.1f s (最初の目閉じ指示は %.0f s)" % (bl_done - t0, G4G6[1][0]))
        if bl_done > cues.get("close1", {}).get("wall", 1e18):
            out.append("  ※ 目閉じ指示の時点でベースラインが終わっていない。結果は参考値")

    # G4
    out.append("\n[G4 目閉じ] 合格: 閉→3 s 以内, 開→2 s 以内, 3/3")
    out.append("  判定値 = 読み上げ終了からの秒 − 反応時間 %.1f s。[ ] は動いた瞬間の眼電 (blink イベント) からの秒 (参考)" % REACT_S)
    g4_ok = 0
    oks = [0, 0]

    def eog_before(ev: Optional[dict], cue: dict) -> Optional[float]:
        if not ev:
            return None
        for e in evs:
            if e["event"] == "blink" and cue["wall_end"] - 0.3 <= e["wall"] <= ev["wall"]:
                return ev["wall"] - e["wall"]
        return None

    def fmt(raw: Optional[float], eog: Optional[float]) -> str:
        if raw is None:
            return "未検出"
        s_ = "%.1f s (読み上げ後 %.1f)" % (raw - REACT_S, raw)
        return s_ + (" [%.1f]" % eog if eog is not None else "")

    for k in (1, 2, 3):
        c, o = cues.get("close%d" % k), cues.get("open%d" % k)
        if not c or not o:
            continue
        nxt = cues.get("close%d" % (k + 1)) or cues.get("jaw_intro")
        ec = first("eyes_closed", c["wall"], o["wall_end"] + 0.5)
        eo = first("eyes_open", o["wall"], (nxt or o)["wall"] if nxt else o["wall_end"] + 6)
        lc = ec["wall"] - c["wall_end"] if ec else None
        lo_ = eo["wall"] - o["wall_end"] if eo else None
        ok_c = lc is not None and lc - REACT_S <= 3.0
        ok_o = lo_ is not None and lo_ - REACT_S <= 2.0
        ok = ok_c and ok_o
        oks[0] += ok_c; oks[1] += ok_o
        g4_ok += ok
        a_closed = alpha_between(c["wall_end"] + 2.0, o["wall"])
        a_open = alpha_between(o["wall_end"] + 2.0, nxt["wall"]) if nxt else float("nan")
        out.append("  %d回目: 閉 %s %s / 開 %s %s" % (
            k, fmt(lc, eog_before(ec, c)), "○" if ok_c else "×", fmt(lo_, eog_before(eo, o)), "○" if ok_o else "×"))
        out.append("         α比z 閉眼中 %+.2f, 開眼後 %+.2f" % (a_closed, a_open))
    pre = alpha_between(bl_done or 0, cues["close1"]["wall"]) if "close1" in cues and bl_done else float("nan")
    out.append("  指示前の開眼安静 α比z 平均 %+.2f" % pre)
    out.append("  → G4 %d/3 %s  (閉 %d/3, 開 %d/3)" % (g4_ok, "○" if g4_ok == 3 else "×", oks[0], oks[1]))

    # G5
    jaw_hits = 0
    for k in range(1, 6):
        c = cues.get("jaw%d" % k)
        if c and first("jaw", c["wall"], c["wall_end"] + 2.5):
            jaw_hits += 1
            mark_all({"double_jaw"}, c["wall"], c["wall_end"] + 2.5)
    q0, q1 = None, None
    if "quiet_start" in cues and "quiet_end" in cues:
        q0, q1 = cues["quiet_start"]["wall_end"] + 1.0, cues["quiet_end"]["wall"]
    fp = {}
    if q0:
        for i, e in enumerate(evs):
            if q0 <= e["wall"] <= q1 and e["event"] in ("jaw", "double_jaw", "eyes_closed"):
                fp[e["event"]] = fp.get(e["event"], 0) + 1
                used.add(i)
    n_fp = sum(fp.values())
    out.append("\n[G5 噛みしめ] 合格: 5 回中 4 回以上, 静止 60 s の誤検出 0")
    out.append("  検出 %d/5, 静止 %.0f s の誤検出 %d %s" % (jaw_hits, (q1 - q0) if q0 else 0, n_fp, fp or ""))
    out.append("  → G5 %s" % ("○" if jaw_hits >= 4 and n_fp == 0 else "×"))

    # G6
    bl_hits = 0
    for k in range(1, 6):
        c = cues.get("blink%d" % k)
        if c and first("blink", c["wall"], c["wall_end"] + 2.0):
            bl_hits += 1
    dbl_hits = 0
    for k in range(1, 4):
        c = cues.get("dbl%d" % k)
        if c and first("double_blink", c["wall"], c["wall_end"] + 2.5):
            dbl_hits += 1
            mark_all({"blink"}, c["wall"], c["wall_end"] + 2.5)
    out.append("\n[G6 まばたき] 合格: 5 回中 4 回以上 + double_blink")
    out.append("  1 回まばたき %d/5, 2 回まばたき → double_blink %d/3" % (bl_hits, dbl_hits))
    out.append("  → G6 %s" % ("○" if bl_hits >= 4 and dbl_hits >= 1 else "×"))
    if q0:
        nat = sum(1 for e in evs if q0 <= e["wall"] <= q1 and e["event"] == "blink")
        out.append("  (参考) 静止 60 s 中の自然なまばたき検出 %d 回" % nat)

    # 指示外のイベント
    stray: Dict[str, int] = {}
    for i, e in enumerate(evs):
        if i in used or (t0 and e["wall"] < t0) or e["event"] in ("blink",) or e["event"].startswith("state:"):
            continue
        if q0 and q0 <= e["wall"] <= q1:
            continue
        stray[e["event"]] = stray.get(e["event"], 0) + 1
    if stray:
        out.append("\n指示の窓の外で出たイベント (まばたき・状態遷移を除く): %s" % stray)

    # 品質
    if status:
        names = ["TP9", "AF7", "AF8", "TP10"]
        rows = [r for r in status if len(r["q"]) == 4 and r["bl"] > 0]
        if rows:
            parts = []
            for i, n in enumerate(names):
                cnt = {k: sum(1 for r in rows if r["q"][i] == k) for k in ("良", "可", "不良")}
                parts.append("%s 良%d%% 可%d%% 不良%d%%" % (n, *(100 * cnt[k] // len(rows) for k in ("良", "可", "不良"))))
            out.append("\n電極品質 (セッション中の割合): " + " / ".join(parts))
    states = [e["event"] for e in evs if e["event"].startswith("state:")]
    if states:
        out.append("状態遷移: %s" % states)
    return "\n".join(out)


# ----------------------------------------------------------------------------
# record
# ----------------------------------------------------------------------------
def cmd_record(a) -> int:
    logs = Path(a.logs_dir); logs.mkdir(parents=True, exist_ok=True)
    data = Path(a.data_dir); data.mkdir(parents=True, exist_ok=True)
    day = datetime.now().strftime("%Y%m%d")
    csv_path = data / ("rec_%s_%s.csv" % (day, a.label))
    if csv_path.exists():
        csv_path = data / ("rec_%s_%s_%s.csv" % (day, a.label, datetime.now().strftime("%H%M")))
    notes = csv_path.with_name(csv_path.stem + "_notes.md")
    sdir = logs / ("session_record_%s" % stamp()); sdir.mkdir(parents=True, exist_ok=True)
    duration = RECORD[-1][0] + 3
    cmd = [sys.executable, "-u", "-m", "eegstate", "record", *common_eeg_args(a),
           "--out", str(csv_path), "--duration", str(duration)]
    print("record 起動: %s" % " ".join(cmd), flush=True)
    started = threading.Event()
    proc = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    info_re = re.compile(r"^(LSL '|Sim |Replay )")
    tee = LineTee(proc, sdir / "record.tsv", on_line=lambda t, l: started.set() if info_re.match(l) else None)
    tee.start()
    wait_for(started, proc, a.lsl_timeout + 10, "record")
    run_schedule(RECORD, sdir / "cues.jsonl", a.mute)
    proc.wait()
    tee.join(timeout=5)
    write_record_notes(csv_path, notes, sdir / "cues.jsonl")
    print("\n保存: %s\nメモ: %s" % (csv_path, notes))
    return 0


def write_record_notes(csv_path: Path, notes: Path, cue_path: Path) -> None:
    first_ts = None
    n_rows = 0
    if csv_path.exists():
        with csv_path.open(encoding="utf-8") as f:
            next(f, None)
            for line in f:
                if not line.strip():
                    continue
                if first_ts is None:
                    first_ts = float(line.split(",", 1)[0])
                n_rows += 1
    cues = [c for c in load_jsonl(cue_path) if c["cue"] != "_t0"]
    lines = ["# %s の記録メモ" % csv_path.name, "",
             "- 作成: %s" % datetime.now().isoformat(timespec="seconds"),
             "- サンプル数: %d (%.1f 秒相当 @256 Hz)" % (n_rows, n_rows / 256.0),
             "- 時刻の基準: CSV 先頭のタイムスタンプ (muselsl は time.time() 基準なのでキューと同じ時計)",
             "- 予定: 0-40 s 開眼安静 / 40-60 s 閉眼 / 60-90 s 開眼安静 / 90-100 s 噛みしめ 3 回 / 100-120 s まばたき 5 回",
             "", "| 録音先頭からの秒 (読み上げ開始) | 読み上げ終了 | キュー | 指示 |", "|---|---|---|---|"]
    for c in cues:
        if first_ts is not None:
            s0, s1 = c["wall"] - first_ts, c["wall_end"] - first_ts
            lines.append("| %.2f | %.2f | %s | %s |" % (s0, s1, c["cue"], c["text"]))
        else:
            lines.append("| ? | ? | %s | %s |" % (c["cue"], c["text"]))
    lines += ["", "## 所見", "- (オーナーの申告・気づいたことをここに追記)", ""]
    notes.write_text("\n".join(lines), encoding="utf-8")


# ----------------------------------------------------------------------------
# calibrate
# ----------------------------------------------------------------------------
def cmd_calibrate(a) -> int:
    logs = Path(a.logs_dir); logs.mkdir(parents=True, exist_ok=True)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, "-u", "-m", "eegstate", "calibrate", *common_eeg_args(a), "--out", str(out)]
    if a.scale != 1.0:
        cmd += ["--scale", str(a.scale)]
    log_path = logs / ("calibrate_%s.tsv" % stamp())
    print("calibrate 起動: %s" % " ".join(cmd), flush=True)
    seg_re = re.compile(r"^次: (\w+)")
    current: Dict[str, Optional[subprocess.Popen]] = {"say": None}

    def on_line(t: float, line: str) -> None:
        m = seg_re.match(line)
        if m and m.group(1) in CALIB_SPEECH:
            p = current["say"]
            if p is not None and p.poll() is None:
                p.terminate()
            current["say"] = speak(CALIB_SPEECH[m.group(1)], a.mute, block=False)
        elif "ピッ" in line:
            beep(a.mute)

    proc = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    tee = LineTee(proc, log_path, on_line=on_line)
    tee.start()
    rc = proc.wait()
    tee.join(timeout=5)
    speak("キャリブレーション終わりです。楽にしてください", a.mute)
    print("ログ: %s (終了コード %d)" % (log_path, rc))
    return rc


# ----------------------------------------------------------------------------
def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp):
        sp.add_argument("--source", choices=["lsl", "sim"], default="lsl")
        sp.add_argument("--notch", type=float, required=True, help="50 (東日本) / 60 (西日本)")
        sp.add_argument("--lsl-timeout", type=float, default=15.0)
        sp.add_argument("--lsl-name")
        sp.add_argument("--mute", action="store_true", help="読み上げない (テスト用)")
        sp.add_argument("--logs-dir", default=str(ROOT / "logs"))
        sp.add_argument("--data-dir", default=str(ROOT / "data"))

    sp = sub.add_parser("g4g6"); common(sp)
    sp.add_argument("--calib"); sp.add_argument("--tag")
    sp.set_defaults(fn=cmd_g4g6)
    sp = sub.add_parser("record"); common(sp)
    sp.add_argument("--label", default="baseline")
    sp.set_defaults(fn=cmd_record)
    sp = sub.add_parser("calibrate"); common(sp)
    sp.add_argument("--out", default=str(ROOT / "data" / "calib.json"))
    sp.add_argument("--scale", type=float, default=1.0)
    sp.set_defaults(fn=cmd_calibrate)
    sp = sub.add_parser("analyze")
    sp.add_argument("session_dir")
    sp.set_defaults(fn=lambda a: print(analyze(Path(a.session_dir))) or 0)

    a = p.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    raise SystemExit(main())
