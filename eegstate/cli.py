"""コマンドライン: view / check / record / calibrate。

  python -m eegstate view --source sim
  python -m eegstate view --source lsl --notch 50
  python -m eegstate view --source replay --file rec.csv
  python -m eegstate check --source lsl
  python -m eegstate record --source lsl --out rec.csv --duration 120
  python -m eegstate calibrate --source lsl --out calib.json
  python -m eegstate view --source lsl --calib calib.json
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy import signal

from .processing import (BANDS, CHANNELS, FRONTAL, TEMPORAL, Calibration, Config, OnlineSOS,
                         StateEngine, band_powers, blink_sos)
from .sources import BaseSource, SimSource, make_source


def _build_source(args: argparse.Namespace) -> BaseSource:
    kw: Dict = {}
    if args.source == "replay":
        if not args.file:
            sys.exit("--file が必要です (muselsl record の CSV)")
        kw.update(path=args.file, speed=args.speed, loop=not args.no_loop)
    elif args.source == "lsl":
        kw.update(timeout=args.lsl_timeout, name=args.lsl_name)
    elif args.source == "sim":
        kw.update(seed=args.seed)
    return make_source(args.source, **kw)


def _build_engine(args: argparse.Namespace, fs: float) -> StateEngine:
    cfg = Config(fs=fs, notch_hz=args.notch)
    calib = Calibration()
    if args.calib:
        p = Path(args.calib)
        if p.exists():
            calib = Calibration.load(p)
            if calib.model_path and not Path(calib.model_path).is_absolute():
                calib.model_path = str(p.parent / calib.model_path)
        else:
            print("キャリブファイルが見つかりません: %s (自動ベースラインで続行)" % p)
    engine = StateEngine(cfg, calib)
    log_path = getattr(args, "events_log", None)
    if log_path:
        engine.event_sink = _jsonl_sink(engine, log_path)
    return engine


def _jsonl_sink(engine: StateEngine, path: str):
    """イベントを 1 行 1 JSON で追記する (GUI を見られないエージェント向け)。"""
    f = open(path, "a", encoding="utf-8")  # noqa: SIM115 - プロセス終了まで開きっぱなし

    def sink(t: float, name: str) -> None:
        rec = {"wall": time.time(), "t_rel": round(t - (engine.t0 if engine.t0 is not None else t), 3),
               "event": name, "state": engine.state, "eyes_closed": engine.eyes_closed,
               "quality": list(engine.quality)}
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        f.flush()

    return sink


QUALITY_JA = {0: "良", 1: "可", 2: "不良"}


def _parse_sim_script(s: str) -> List[Tuple[float, str]]:
    out = []
    for part in s.split(","):
        part = part.strip()
        if not part:
            continue
        at, action = part.split(":", 1)
        out.append((float(at), action.strip()))
    return sorted(out)


def _apply_sim_script(src: SimSource, script: List[Tuple[float, str]], elapsed: float, fired: set) -> None:
    for i, (at, action) in enumerate(script):
        if i in fired or elapsed < at:
            continue
        fired.add(i)
        if action in SimSource.STATES:
            src.set_state(action)
        elif action == "eyes_on":
            src.eyes_closed = True
        elif action == "eyes_off":
            src.eyes_closed = False
        elif action == "blink":
            src.blink()
        elif action == "double_blink":
            src.double_blink()
        elif action == "jaw":
            src.jaw(0.6)
        elif action.startswith("bad:"):
            src.bad_channels.add(int(action[4:]))
        elif action.startswith("good:"):
            src.bad_channels.discard(int(action[5:]))
        else:
            print("[sim] 不明なアクション: %s" % action)
            continue
        print("%7.1fs  [sim] %s" % (elapsed, action), flush=True)


# ----------------------------------------------------------------------------
def cmd_view(args: argparse.Namespace) -> int:
    from .dashboard import run_dashboard  # Qt は必要な時だけ import
    src = _build_source(args)
    if args.source == "lsl":
        print("LSL ストリームを探しています (最大 %.0f 秒)..." % args.lsl_timeout)
        src.start()
        print(src.info())
    engine = _build_engine(args, src.fs)
    title = "eegstate — %s" % args.source
    return run_dashboard(src, engine, title=title, auto_quit_s=args.auto_quit)


# ----------------------------------------------------------------------------
def _pull_for(src: BaseSource, seconds: float, on_chunk=None) -> Tuple[np.ndarray, np.ndarray]:
    xs, ts = [], []
    t0 = time.time()
    while time.time() - t0 < seconds:
        chunk = src.read()
        if chunk is None:
            time.sleep(0.005)
            continue
        x, t = chunk
        xs.append(x)
        ts.append(t)
        if on_chunk:
            on_chunk(x, t)
    if not xs:
        return np.zeros((0, 4)), np.zeros(0)
    return np.vstack(xs), np.concatenate(ts)


def cmd_check(args: argparse.Namespace) -> int:
    src = _build_source(args)
    print("接続中...")
    src.start()
    print(src.info())
    engine = _build_engine(args, src.fs)
    print("%.0f 秒間データを取ります。Muse を装着して静かにしていてください。" % args.duration)
    x, t = _pull_for(src, args.duration, on_chunk=engine.process)
    src.stop()
    if x.shape[0] == 0:
        print("データが 1 サンプルも来ませんでした。BlueMuse の Start streaming / 電源 / 距離を確認。")
        return 1
    n = x.shape[0]
    dt = np.diff(t)
    print("サンプル数 %d, 実効 %.1f Hz (公称 %.0f), 最大ギャップ %.3f s" % (
        n, n / max(t[-1] - t[0], 1e-6), src.fs, float(dt.max()) if dt.size else 0.0))
    s = engine.snapshot()
    names = {0: "良", 1: "可", 2: "不良"}
    for i, ch in enumerate(CHANNELS):
        col = x[:, i]
        print("  %-4s 平均 %8.1f  std %7.1f  |x|>500 %4.1f%%  品質: %s" % (
            ch, col.mean(), col.std(), 100 * np.mean(np.abs(col - col.mean()) > 500), names[s.quality[i]]))
    print("帯域 log10 パワー (TP9/AF7/AF8/TP10):")
    for j, b in enumerate(BANDS):
        print("  %-6s %s" % (b, "  ".join("%5.2f" % v for v in s.bands_log[:, j])))
    print("判定: 耳の 2ch が『良』で α 帯が θ/β より高めなら OK。『不良』はゴムの接触を疑う。")
    return 0


# ----------------------------------------------------------------------------
def cmd_monitor(args: argparse.Namespace) -> int:
    """GUI 無しで状態とイベントを標準出力に流す。エージェントや SSH 越しの確認用。"""
    src = _build_source(args)
    src.start()
    print(src.info())
    engine = _build_engine(args, src.fs)
    script = _parse_sim_script(args.sim_script) if (args.sim_script and isinstance(src, SimSource)) else []
    if script:
        src.natural_blinks = args.sim_natural_blinks
    fired: set = set()
    seen = 0
    t0 = time.time()
    last_status = -1e9
    print("時刻     状態            候補        目  噛  品質[TP9 AF7 AF8 TP10]  集中z  α比z  θz   判定  BL")
    try:
        while args.duration <= 0 or time.time() - t0 < args.duration:
            el = time.time() - t0
            if script:
                _apply_sim_script(src, script, el, fired)
            chunk = src.read()
            if chunk is None:
                time.sleep(0.005)
                continue
            engine.process(*chunk)
            if engine.n_events_total != seen:
                new = engine.n_events_total - seen
                for t, name in list(engine.events)[-new:]:
                    print("%7.1fs  EVENT %s" % (t - (engine.t0 or t), name), flush=True)
                seen = engine.n_events_total
            if el - last_status >= args.interval:
                last_status = el
                s = engine.snapshot()
                cand = ("→%s %3.0f%%" % (s.candidate, 100 * s.candidate_progress)) if s.candidate != s.state else ""
                print("%7.1fs  %-8s %-12s %s   %s   [%s]  %+5.2f %+5.2f %+5.2f  %-5s %3.0f%%" % (
                    s.elapsed, s.state, cand, "閉" if s.eyes_closed else "開", "噛" if s.jaw_active else "－",
                    " ".join("%-2s" % QUALITY_JA[q] for q in s.quality),
                    s.engagement_z, s.alpha_ratio_z, s.theta_z, s.mode, 100 * s.baseline_progress), flush=True)
    except KeyboardInterrupt:
        pass
    src.stop()
    s = engine.snapshot()
    print("\n--- まとめ ---")
    print("経過 %.0f s, 品質 %s" % (s.elapsed, [QUALITY_JA[q] for q in s.quality]))
    print("イベント数: %s" % s.counts)
    print("状態遷移: %s" % [n for _, n in engine.events if n.startswith("state:")])
    return 0


# ----------------------------------------------------------------------------
def cmd_record(args: argparse.Namespace) -> int:
    src = _build_source(args)
    src.start()
    print(src.info())
    out = Path(args.out)
    n = 0
    t0 = time.time()
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["timestamps", *CHANNELS, "Marker"])
        try:
            while args.duration <= 0 or time.time() - t0 < args.duration:
                chunk = src.read()
                if chunk is None:
                    time.sleep(0.005)
                    continue
                x, t = chunk
                for row, tt in zip(x, t):
                    w.writerow([repr(float(tt)), *("%.3f" % v for v in row), 0])
                n += x.shape[0]
                if n % int(src.fs * 5) < x.shape[0]:
                    print("\r%6.1f s  %d samples" % (time.time() - t0, n), end="", flush=True)
        except KeyboardInterrupt:
            pass
    src.stop()
    print("\n保存: %s (%d samples)" % (out, n))
    return 0


# ----------------------------------------------------------------------------
SEGMENTS: List[Tuple[str, float, str]] = [
    ("rest_open", 30, "目を開けて楽に。画面の一点をぼんやり見る (これがベースライン)"),
    ("eyes_closed", 20, "目を閉じる"),
    ("relax", 40, "目を開けたまま深呼吸。何も考えない"),
    ("focus", 40, "暗算: 1000 から 7 を引き続ける (声に出さない)"),
    ("blinks", 16, "『ピッ』に合わせて 1 回まばたき"),
    ("jaw", 16, "『ピッ』に合わせて 1 回噛みしめ (0.5 秒くらい)"),
]
PREROLL_S = 4.0


def cmd_calibrate(args: argparse.Namespace) -> int:
    src = _build_source(args)
    src.start()
    print(src.info())
    sim = src if isinstance(src, SimSource) else None
    if sim is not None:
        sim.natural_blinks = False
    fs = src.fs
    xs: List[np.ndarray] = []
    labels: List[np.ndarray] = []
    total = sum(d for _, d, _ in SEGMENTS) + PREROLL_S * len(SEGMENTS)
    print("キャリブレーション開始。所要 %.0f 秒。姿勢を変えず、電極を触らないこと。\n" % total)

    def collect(seconds: float, label: str, cues: Optional[List[float]] = None, cue_fn=None) -> None:
        t0 = time.time()
        fired = set()
        last_shown = -1
        while True:
            el = time.time() - t0
            if el >= seconds:
                break
            chunk = src.read()
            if chunk is not None:
                x, _ = chunk
                xs.append(x)
                labels.append(np.array([label] * x.shape[0], dtype=object))
            if cues:
                for i, c in enumerate(cues):
                    if i not in fired and el >= c:
                        fired.add(i)
                        print("\a ピッ", flush=True)
                        if cue_fn:
                            cue_fn()
            sec = int(seconds - el)
            if sec != last_shown:
                last_shown = sec
                print("\r   残り %2d 秒 " % sec, end="", flush=True)
            time.sleep(0.005)
        print("\r   完了        ")

    scale = getattr(args, "scale", 1.0) or 1.0
    for name, dur, instr in SEGMENTS:
        dur = dur * scale
        print("次: %s — %s" % (name, instr))
        if sim is not None:
            sim.eyes_closed = name == "eyes_closed"
            sim.set_state({"relax": "relax", "focus": "focus"}.get(name, "neutral"))
        collect(PREROLL_S * scale, "transition")
        cues, fn = None, None
        if name == "blinks":
            cues = [2.0 + 1.5 * i for i in range(9)]
            fn = sim.blink if sim is not None else None
        elif name == "jaw":
            cues = [2.0 + 3.0 * i for i in range(5)]
            fn = (lambda: sim.jaw(0.5)) if sim is not None else None
        print("開始: %s" % name)
        collect(dur, name, cues, fn)
    src.stop()

    x = np.vstack(xs)
    lab = np.concatenate(labels)
    calib, report = fit_calibration(x, lab, fs, notch=args.notch, out_dir=Path(args.out).parent)
    calib.save(args.out)
    print("\n".join(report))
    print("\n保存: %s" % args.out)
    print("使い方: python -m eegstate view --source %s --calib %s" % (args.source, args.out))
    return 0


def fit_calibration(x: np.ndarray, lab: np.ndarray, fs: float, notch: float = 50.0,
                    out_dir: Optional[Path] = None) -> Tuple[Calibration, List[str]]:
    """録音データ (n, 4) とサンプル単位のラベルからキャリブレーションを作る。"""
    n_ch = x.shape[1]
    b, a = signal.iirnotch(notch, Q=30.0, fs=fs)
    xn = OnlineSOS(signal.tf2sos(b, a), n_ch)(x)
    y = OnlineSOS(signal.butter(2, (1.0, 45.0), btype="bandpass", fs=fs, output="sos"), n_ch)(xn)
    f_blink = OnlineSOS(blink_sos(fs), 1)(xn[:, FRONTAL].mean(axis=1, keepdims=True))[:, 0]
    emg = OnlineSOS(signal.butter(4, (20.0, 45.0), btype="bandpass", fs=fs, output="sos"), 2)(y[:, TEMPORAL])

    win, hop = int(2.0 * fs), int(0.5 * fs)
    feats, segs, ar_l, eng_l, th_l, rms_l, blinkmax_l = [], [], [], [], [], [], []
    for start in range(0, y.shape[0] - win + 1, hop):
        sl = slice(start, start + win)
        seg_lab = lab[sl]
        if (seg_lab == seg_lab[0]).mean() < 0.95:
            continue
        w = y[sl]
        if np.any(np.std(w, axis=0) > 150.0):
            continue
        bp = band_powers(w, fs)
        lp = np.log10(bp)
        th, al, be = bp[:, 1], bp[:, 2], bp[:, 3]
        feats.append(lp.ravel())
        segs.append(str(seg_lab[0]))
        ar_l.append(float(np.mean(np.log10(al / (th + be))[TEMPORAL])))
        eng_l.append(float(np.mean(np.log10(be / (al + th)))))
        th_l.append(float(np.mean(np.log10(th / (al + be)))))
        e = emg[start + win - int(0.25 * fs): start + win]
        rms_l.append(float(np.sqrt(np.mean(e ** 2))))
        blinkmax_l.append(float(np.max(np.abs(f_blink[sl]))))
    F = np.array(feats); S = np.array(segs)
    ar = np.array(ar_l); eng = np.array(eng_l); th = np.array(th_l); rms = np.array(rms_l)
    report: List[str] = []
    c = Calibration(created=datetime.now().isoformat(timespec="seconds"))

    def m(mask: np.ndarray, v: np.ndarray) -> Tuple[float, float]:
        # std には下限を置く (短い・安定しすぎた録音で z スコアが暴れるのを防ぐ)
        return (float(np.mean(v[mask])), float(max(np.std(v[mask]), 0.05))) if mask.any() else (float("nan"), float("nan"))

    rest = S == "rest_open"; ec = S == "eyes_closed"; rl = S == "relax"; fo = S == "focus"
    state_mask = rest | rl | fo
    c.alpha_open_mean, c.alpha_open_std = m(rest, ar)
    c.alpha_closed_mean, _ = m(ec, ar)
    c.eng_mean, c.eng_std = m(rest, eng)        # z スコアの基準は開眼安静
    c.eng_relax_mean, _ = m(rl, eng)
    c.eng_neutral_mean, _ = m(rest, eng)
    c.eng_focus_mean, _ = m(fo, eng)
    c.theta_mean, c.theta_std = m(rest, th)
    if state_mask.any():
        c.band_mean = [float(v) for v in F[state_mask].mean(axis=0)]
        c.band_std = [float(v) + 1e-6 for v in F[state_mask].std(axis=0)]

    # まばたき閾値: blinks 区間の額振幅の上位から半分
    bl = S == "blinks"
    if bl.any():
        peaks = np.sort(np.array(blinkmax_l)[bl])[::-1][:6]
        c.blink_thr_uv = max(40.0, 0.5 * float(np.median(peaks)))
    # 噛みしめ: rest 区間の RMS を基準に jaw 区間の上位との中間
    jw = S == "jaw"
    if rest.any():
        c.jaw_base_rms = float(np.median(rms[rest]))
        if jw.any():
            top = np.sort(rms[jw])[::-1][:5]
            ratio = float(np.median(top)) / max(c.jaw_base_rms, 1e-6)
            c.jaw_ratio_thr = float(np.clip(0.35 * ratio, 2.5, 8.0))

    # 分離度の報告
    if ec.any() and rest.any():
        d = (c.alpha_closed_mean - c.alpha_open_mean) / c.alpha_open_std
        report.append("目閉じ: α比 開眼 %.2f → 閉眼 %.2f (差 %.1f σ) %s" % (
            c.alpha_open_mean, c.alpha_closed_mean, d, "OK" if d > 2 else "弱い: 耳の電極の接触を確認"))
    if rl.any() and fo.any():
        sd = float(np.std(np.concatenate([eng[rl], eng[fo]])) + 1e-6)
        d = (c.eng_focus_mean - c.eng_relax_mean) / sd
        report.append("集中/リラックス: 集中度 リラックス %.2f → 集中 %.2f (差 %.1f σ) %s" % (
            c.eng_relax_mean, c.eng_focus_mean, d, "OK" if d > 1 else "弱い: 暗算を本気でやるか、呼吸をもっと緩める"))
    if c.blink_thr_uv:
        report.append("まばたき閾値: %.0f µV" % c.blink_thr_uv)
    if c.jaw_ratio_thr:
        report.append("噛みしめ: 基準 RMS %.1f µV, 閾値 %.1f 倍" % (c.jaw_base_rms, c.jaw_ratio_thr))

    # LDA (任意): relax / rest_open / focus の 3 クラス
    try:
        from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
        import joblib
        if rl.sum() >= 10 and rest.sum() >= 10 and fo.sum() >= 10 and c.band_mean:
            Z = (F - np.array(c.band_mean)) / np.array(c.band_std)
            yv = np.where(rl, "RELAX", np.where(fo, "FOCUS", "NEUTRAL"))
            tr = np.zeros(len(S), dtype=bool); te = np.zeros(len(S), dtype=bool)
            for mask in (rl, rest, fo):
                idx = np.where(mask)[0]
                k = int(len(idx) * 0.7)
                tr[idx[:k]] = True; te[idx[k:]] = True
            lda = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(Z[tr], yv[tr])
            acc = float(np.mean(lda.predict(Z[te]) == yv[te]))
            lda = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(Z[state_mask], yv[state_mask])
            model_path = (out_dir or Path(".")) / "model.joblib"
            joblib.dump(lda, model_path)
            c.model_path = model_path.name
            report.append("LDA 3状態 (時間順ホールドアウト 30%%): 正解率 %.0f%% → %s" % (100 * acc, model_path))
    except ImportError:
        report.append("scikit-learn が無いので LDA は省略 (ルール判定のみ)")
    c.notes = "windows=%d" % len(S)
    return c, report


# ----------------------------------------------------------------------------
def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(prog="eegstate", description="Muse 2016 リアルタイム脳波状態モニタ")
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("--source", choices=["sim", "lsl", "replay"], default="sim")
        sp.add_argument("--file", help="replay 用 CSV")
        sp.add_argument("--speed", type=float, default=1.0, help="replay 速度")
        sp.add_argument("--no-loop", action="store_true", help="replay をループしない")
        sp.add_argument("--notch", type=float, default=50.0, help="商用電源 50 (東日本) / 60 (西日本)")
        sp.add_argument("--calib", help="calibrate が作った calib.json")
        sp.add_argument("--lsl-timeout", type=float, default=15.0)
        sp.add_argument("--lsl-name", help="LSL ストリーム名で指定したい時")
        sp.add_argument("--seed", type=int, default=0, help="sim の乱数シード")
        sp.add_argument("--events-log", help="イベントを JSONL で追記するファイル")

    sp = sub.add_parser("view", help="ダッシュボードを開く"); common(sp)
    sp.add_argument("--auto-quit", type=float, default=None, help=argparse.SUPPRESS)
    sp.set_defaults(fn=cmd_view)
    sp = sub.add_parser("check", help="接続と信号品質を確認"); common(sp)
    sp.add_argument("--duration", type=float, default=8.0)
    sp.set_defaults(fn=cmd_check)
    sp = sub.add_parser("monitor", help="GUI 無しで状態とイベントを標準出力に流す"); common(sp)
    sp.add_argument("--duration", type=float, default=0.0, help="秒 (0 なら Ctrl+C まで)")
    sp.add_argument("--interval", type=float, default=1.0, help="状態行の間隔 (秒)")
    sp.add_argument("--sim-script", help='sim 用: "25:eyes_on,31:eyes_off,36:jaw,39:double_blink,45:focus"')
    sp.add_argument("--sim-natural-blinks", action="store_true", help="sim-script 使用時も自然まばたきを入れる")
    sp.set_defaults(fn=cmd_monitor)
    sp = sub.add_parser("record", help="CSV に録音"); common(sp)
    sp.add_argument("--out", default="rec.csv")
    sp.add_argument("--duration", type=float, default=0.0, help="秒 (0 なら Ctrl+C まで)")
    sp.set_defaults(fn=cmd_record)
    sp = sub.add_parser("calibrate", help="本人用の閾値と LDA を作る (約 3 分)"); common(sp)
    sp.add_argument("--out", default="calib.json")
    sp.add_argument("--scale", type=float, default=1.0, help=argparse.SUPPRESS)  # テスト用に短縮
    sp.set_defaults(fn=cmd_calibrate)

    args = p.parse_args(argv)
    try:
        return args.fn(args)
    except RuntimeError as e:
        print("エラー:", e)
        return 1


if __name__ == "__main__":
    sys.exit(main())
