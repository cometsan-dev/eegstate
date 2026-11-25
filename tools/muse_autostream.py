"""Muse の LSL ストリームを自動で用意する部品 (neuro_play.py などの GUI から使う)。

手で `muselsl stream` を起動する手間を省く。StreamKeeper を作って start() すると、裏のスレッドが
  1. 既に LSL の EEG ストリーム (名前 lsl_name) があれば、それを使う (muselsl は起動しない)
  2. 無ければ muselsl stream を自分で起動し、ストリームが出るまで待つ
  3. 起動した muselsl が止まったら (Muse が見つからない・切れた)、3 秒後に起動し直す
を繰り返す。GUI は connected / status を読むだけでよい。終わるときは stop() (自分で起動した muselsl だけ止める)。

  python tools/muse_autostream.py --seconds 60                      # 状態の変化を 60 秒表示して止める
  python tools/muse_autostream.py --address 00:55:DA:B7:D7:C4 --log <ログ>
  python tools/muse_autostream.py --lsl-name FakeMuse --no-auto     # 既存のストリームを探すだけ

Windows : .venv の muselsl.exe (無ければ python -m muselsl) を窓なしで起動。出力は --log に追記
macOS   : Bluetooth の権限のため tools/term.sh 経由で Terminal.app から起動 (AGENTS.md)。PID は logs/<name>.pid
"""
from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import List, Optional

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent
sys.path.insert(0, str(TOOLS))

IS_WIN = sys.platform == "win32"
IS_MAC = sys.platform == "darwin"

RESOLVE_TIMEOUT = 2.0     # 1 回の探索の待ち (秒)
POLL_S = 2.0              # 探索の間隔 (秒)
RESPAWN_WAIT = 3.0        # muselsl が止まってから起動し直すまで (秒)
LOST_GRACE = 6.0          # ストリームが消えてから「切れた」とみなすまで (秒)


def resolve(name: str, timeout: float = RESOLVE_TIMEOUT):
    """LSL の EEG ストリームを探す。見つからなければ空のリスト。"""
    import pylsl
    if IS_WIN:                                  # muselsl と BlueMuse の両方の名前を探す
        from win_compat import resolve_stream
        return resolve_stream(name, "EEG", timeout)
    return pylsl.resolve_bypred("name='%s' and type='EEG'" % name, 1, timeout)


def muselsl_cmd() -> List[str]:
    """muselsl の起動コマンド。venv の muselsl(.exe) があればそれ、無ければ python -m muselsl。"""
    exe = Path(sys.executable).parent / ("muselsl.exe" if IS_WIN else "muselsl")
    if exe.exists():
        return [str(exe)]
    return [sys.executable, "-m", "muselsl"]


class StreamKeeper:
    def __init__(self, lsl_name: str = "Muse", address: Optional[str] = None, muse_name: Optional[str] = None,
                 log_path: Optional[Path] = None, auto: bool = True):
        self.lsl_name = lsl_name
        self.address = address
        self.muse_name = muse_name
        self.log_path = Path(log_path) if log_path else None
        self.auto = auto
        # GUI が読む状態 (代入だけなので、別スレッドから読んでよい)
        self.connected = False
        self.status = "準備中"
        self.spawned = False
        self.attempts = 0                       # muselsl を起動した回数
        self._proc: Optional[subprocess.Popen] = None   # Windows: 起動した muselsl
        self._mac_pid: Optional[int] = None             # macOS: term.sh が書いた PID
        self._mac_pidfile: Optional[Path] = None
        self._mac_started = 0.0
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None

    # ------------------------------------------------------------------
    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="StreamKeeper", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        """自分で起動した muselsl だけを止める (別に起動されたものには触らない)。"""
        self._stop.set()
        if self._thread and self._thread is not threading.current_thread():
            self._thread.join(timeout=RESOLVE_TIMEOUT + 2)
        self._kill_ours()
        self.connected = False
        self.status = "停止"

    # ------------------------------------------------------------------
    def _set(self, status: str, connected: Optional[bool] = None) -> None:
        if connected is not None:
            self.connected = connected
        self.status = status

    def _sleep(self, s: float) -> bool:
        """s 秒待つ。stop() されたら True。"""
        return self._stop.wait(s)

    def _run(self) -> None:
        try:
            self._loop()
        except Exception as e:                  # 落ちても GUI は動き続けるように
            self._set("自動接続のエラー: %s" % e, False)

    def _loop(self) -> None:
        self._set("ストリームを探しています")
        if resolve(self.lsl_name):
            self._set("既存のストリームに接続", True)
        elif self.auto:
            self._spawn()
        else:
            self._set("muselsl stream を別に起動してください", False)

        lost_since: Optional[float] = None
        while not self._stop.is_set():
            if self._sleep(POLL_S):
                break
            found = bool(resolve(self.lsl_name))
            if self._stop.is_set():
                break
            if found:
                lost_since = None
                self._set("接続済み" if self.spawned else "既存のストリームに接続", True)
                continue

            # ストリームが見えない
            now = time.monotonic()
            if self.connected:
                if lost_since is None:
                    lost_since = now
                if now - lost_since < LOST_GRACE:
                    continue                    # 一瞬見えないだけかもしれない
                self._set("ストリームが消えた", False)
            lost_since = None

            if not self.auto:
                self._set("muselsl stream を別に起動してください", False)
                continue
            if self.spawned and self._alive():
                # muselsl は動いている (Muse を探している・繋ぎ直している) → 待つ
                self._set("Muse を探しています (muselsl %d 回目)" % self.attempts, False)
                continue
            # 自分の muselsl が止まった、または (既存のものが消えて) まだ起動していない
            if self.spawned:
                self._set("muselsl が止まった → %d 秒後に再起動" % RESPAWN_WAIT, False)
                if self._sleep(RESPAWN_WAIT):
                    break
            self._spawn()

    # ------------------------------------------------------------------
    def _args(self) -> List[str]:
        a = ["stream", "--retries", "3", "--acc", "--gyro"]
        if self.address:
            a += ["--address", self.address]
        if self.muse_name:
            a += ["--name", self.muse_name]
        return a

    def _spawn(self) -> None:
        with self._lock:
            if self._stop.is_set():
                return
            self._kill_ours()
            self.attempts += 1
            self._set("muselsl 起動中 (%d 回目)…" % self.attempts, False)
            try:
                if IS_MAC:
                    self._spawn_mac()
                else:
                    self._spawn_popen()
                self.spawned = True
            except Exception as e:
                self._set("muselsl を起動できない: %s" % e, False)

    def _spawn_popen(self) -> None:
        cmd = muselsl_cmd() + self._args()
        env = dict(os.environ, PYTHONUNBUFFERED="1")
        out = subprocess.DEVNULL
        if self.log_path:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            out = open(self.log_path, "a", encoding="utf-8", errors="replace")
            out.write("\n[start %s] (%d 回目) %s\n" % (datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                                                     self.attempts, subprocess.list2cmdline(cmd)))
            out.flush()
        flags = subprocess.CREATE_NO_WINDOW if IS_WIN else 0
        try:
            self._proc = subprocess.Popen(cmd, stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                          env=env, cwd=str(ROOT), creationflags=flags)
        finally:
            if out is not subprocess.DEVNULL:
                out.close()                     # 子プロセスが自分の複製を持つので、こちらは閉じてよい

    def _spawn_mac(self) -> None:
        # ログ名は毎回変える (term.sh は同じ名前のログを空にする)
        base = self.log_path.stem if self.log_path else "muselsl_%s" % datetime.now().strftime("%Y%m%d_%H%M%S")
        name = "%s_%d" % (base, self.attempts)
        self._mac_pidfile = ROOT / "logs" / ("%s.pid" % name)
        self._mac_pid = None
        self._mac_started = time.monotonic()
        subprocess.run([str(TOOLS / "term.sh"), name, "muselsl"] + self._args(), cwd=str(ROOT),
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)

    def _mac_read_pid(self) -> Optional[int]:
        if self._mac_pid is None and self._mac_pidfile and self._mac_pidfile.exists():
            try:
                self._mac_pid = int(self._mac_pidfile.read_text().strip())
            except ValueError:
                pass
        return self._mac_pid

    def _alive(self) -> bool:
        if IS_MAC:
            pid = self._mac_read_pid()
            if pid is None:                     # Terminal がまだ PID を書いていない
                return time.monotonic() - self._mac_started < 15.0
            try:
                os.kill(pid, 0)
                return True
            except OSError:
                return False
        return self._proc is not None and self._proc.poll() is None

    def _kill_ours(self) -> None:
        """自分で起動した muselsl (と子プロセス) を止める。"""
        if IS_MAC:
            pid = self._mac_read_pid()
            if pid is not None:
                try:
                    os.kill(pid, signal.SIGINT)
                except OSError:
                    pass
            self._mac_pid = None
            self._mac_pidfile = None
            return
        p, self._proc = self._proc, None
        if p is None or p.poll() is not None:
            return
        if IS_WIN:
            # muselsl.exe・venv の python.exe は本体の python を子として起動するので、木ごと止める
            subprocess.run(["taskkill", "/PID", str(p.pid), "/T", "/F"], stdout=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL, creationflags=subprocess.CREATE_NO_WINDOW)
        else:
            p.terminate()
        try:
            p.wait(timeout=3)
        except subprocess.TimeoutExpired:
            p.kill()
            try:
                p.wait(timeout=2)
            except subprocess.TimeoutExpired:
                pass


# ---------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(description="Muse の LSL ストリームを自動で用意し、状態の変化を表示する")
    ap.add_argument("--seconds", type=float, default=60.0, help="この秒数だけ動かして止める")
    ap.add_argument("--address", default=None, help="Muse の MAC アドレス (muselsl stream --address)")
    ap.add_argument("--name", default=None, help="Muse の名前 (例 Muse-D7C4, muselsl stream --name)")
    ap.add_argument("--lsl-name", default="Muse", help="探す LSL ストリームの名前")
    ap.add_argument("--no-auto", action="store_true", help="muselsl を起動せず、探すだけ")
    ap.add_argument("--log", default=None, help="muselsl の出力を追記するファイル")
    a = ap.parse_args()

    k = StreamKeeper(a.lsl_name, a.address, a.name, Path(a.log) if a.log else None, auto=not a.no_auto)
    k.start()
    t0 = time.monotonic()
    last = None
    try:
        while time.monotonic() - t0 < a.seconds:
            cur = (k.status, k.connected, k.spawned)
            if cur != last:
                print("%5.1f s  %s  (connected=%s spawned=%s)" % (time.monotonic() - t0, *cur), flush=True)
                last = cur
            time.sleep(0.2)
    except KeyboardInterrupt:
        pass
    finally:
        k.stop()
        print("%5.1f s  %s" % (time.monotonic() - t0, k.status), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
