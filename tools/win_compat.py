"""Windows 版の部品。Mac の mouse_delta.py / say / afplay / App Nap 対策と同じ役割を、Windows の仕組みで行う。

gyro_look.py・direction_cues.py・contact_meter.py は、Windows (sys.platform == "win32") のときだけこれを使う。
Mac の処理 (mouse_delta.py など) はそのまま残してあり、Mac では今までどおり動く。

  マウス・キー : SendInput で「動いた量」だけを送る (カーソル位置は指定しない)。マイクラの「Raw Input」でも受け付ける
  送り先の判定 : 前面の窓のプロセスが、Noha 用のゲームフォルダ (--gameDir) で起動したマイクラ (javaw.exe) のときだけ送る
  ゲーム中か   : カーソルが隠れているか (GetCursorInfo)。マイクラはゲーム中カーソルを隠し、メニューでは出す
  声           : Windows の音声合成 (System.Speech、日本語の声 Haruka など)
  省電力       : 後ろに回ったアプリのタイマーを間引く Windows 11 の電力調整 (EcoQoS) を、このプロセスだけ止める

  python tools/win_compat.py --selftest     # 小さな移動量を送り、カーソル位置が変わらないことを確かめる (マウスに触らずに)
  python tools/win_compat.py --test-spin    # Noha 用のマイクラが前面になったら 右 90° → 左 90° → 下 30° → 上 30° 回す
  python tools/win_compat.py --say "テストです"
  python tools/win_compat.py --front        # 前面の窓の判定を 10 秒表示 (送り先の確認用)

注意:
  - マイクラを「管理者として実行」していると、普通の権限のこちらからは入力を送れない (Windows の制限)。どちらも普通の権限で動かす
  - マイクラはウィンドウ表示かボーダーレスで。全画面 (排他) だと正面の目印が見えない
"""
from __future__ import annotations

import argparse
import base64
import ctypes
import os
import re
import subprocess
import sys
import threading
import time
from ctypes import wintypes
from pathlib import Path
from typing import Optional

# マイクラの感度 100% (既定) では 1 カウント = 0.15°
MC_COUNTS_PER_DEG = 1 / 0.15
# Noha 専用のゲームフォルダ (このリポジトリの隣の minecraft)。ランチャーの起動構成でこのフォルダを指定する
NOHA_GAME_DIR = str(Path(__file__).resolve().parent.parent.parent / "minecraft")
# 名前に Minecraft が入るが、送る相手ではないもの (ランチャー)
EXCLUDE_EXES = {"minecraft.exe": "マイクラのランチャー (送らない)",
                "minecraftlauncher.exe": "マイクラのランチャー (送らない)"}
GAME_EXES = {"javaw.exe", "java.exe"}

# mouse_delta.py / dir_decoder.py が使う macOS の仮想キーコード → Windows のスキャンコード
MAC_TO_SCAN = {13: 0x11, 1: 0x1F, 0: 0x1E, 2: 0x20}   # W S A D

IS_WIN = sys.platform == "win32"

# ---------------------------------------------------------------------------
# Win32 API
# ---------------------------------------------------------------------------
INPUT_MOUSE, INPUT_KEYBOARD = 0, 1
MOUSEEVENTF_MOVE = 0x0001
MOUSEEVENTF_LEFTDOWN = 0x0002
MOUSEEVENTF_LEFTUP = 0x0004
KEYEVENTF_KEYUP = 0x0002
KEYEVENTF_SCANCODE = 0x0008
CURSOR_SHOWING = 0x00000001
PROCESS_QUERY_LIMITED_INFORMATION = 0x1000

ULONG_PTR = ctypes.c_size_t


class MOUSEINPUT(ctypes.Structure):
    _fields_ = [("dx", wintypes.LONG), ("dy", wintypes.LONG), ("mouseData", wintypes.DWORD),
                ("dwFlags", wintypes.DWORD), ("time", wintypes.DWORD), ("dwExtraInfo", ULONG_PTR)]


class KEYBDINPUT(ctypes.Structure):
    _fields_ = [("wVk", wintypes.WORD), ("wScan", wintypes.WORD), ("dwFlags", wintypes.DWORD),
                ("time", wintypes.DWORD), ("dwExtraInfo", ULONG_PTR)]


class HARDWAREINPUT(ctypes.Structure):
    _fields_ = [("uMsg", wintypes.DWORD), ("wParamL", wintypes.WORD), ("wParamH", wintypes.WORD)]


class _INPUTUNION(ctypes.Union):
    _fields_ = [("mi", MOUSEINPUT), ("ki", KEYBDINPUT), ("hi", HARDWAREINPUT)]


class INPUT(ctypes.Structure):
    _fields_ = [("type", wintypes.DWORD), ("u", _INPUTUNION)]


class CURSORINFO(ctypes.Structure):
    _fields_ = [("cbSize", wintypes.DWORD), ("flags", wintypes.DWORD), ("hCursor", wintypes.HANDLE),
                ("ptScreenPos", wintypes.POINT)]


class _Point:
    """mouse_delta.CGPoint と同じく .x .y を持つ"""

    def __init__(self, x: float, y: float):
        self.x, self.y = float(x), float(y)


def _user32():
    u = ctypes.WinDLL("user32", use_last_error=True)
    u.SendInput.argtypes = [wintypes.UINT, ctypes.POINTER(INPUT), ctypes.c_int]
    u.SendInput.restype = wintypes.UINT
    u.GetCursorInfo.argtypes = [ctypes.POINTER(CURSORINFO)]
    u.GetCursorInfo.restype = wintypes.BOOL
    u.GetCursorPos.argtypes = [ctypes.POINTER(wintypes.POINT)]
    u.GetForegroundWindow.restype = wintypes.HWND
    u.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
    u.GetWindowThreadProcessId.restype = wintypes.DWORD
    u.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
    u.GetWindowRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
    try:
        u.GetDpiForWindow.argtypes = [wintypes.HWND]
        u.GetDpiForWindow.restype = wintypes.UINT
    except AttributeError:
        pass
    return u


class MouseDelta:
    """mouse_delta.MouseDelta の Windows 版 (同じメソッド名)。"""

    def __init__(self, tap: str = "hid"):   # tap は Mac 用。Windows では使わない
        self.u = _user32()
        self.ax = 0.0
        self.ay = 0.0

    def trusted(self) -> bool:
        """Windows にはアクセシビリティの許可は無い。管理者で動くアプリには送れないことだけ注意。"""
        return True

    def _send(self, *inputs: INPUT) -> None:
        arr = (INPUT * len(inputs))(*inputs)
        self.u.SendInput(len(inputs), arr, ctypes.sizeof(INPUT))

    def _mouse(self, dx: int, dy: int, flags: int) -> INPUT:
        i = INPUT(type=INPUT_MOUSE)
        i.u.mi = MOUSEINPUT(dx=int(dx), dy=int(dy), mouseData=0, dwFlags=flags, time=0, dwExtraInfo=0)
        return i

    def cursor(self) -> _Point:
        p = wintypes.POINT()
        self.u.GetCursorPos(ctypes.byref(p))
        return _Point(p.x, p.y)

    def move(self, dx: float, dy: float) -> tuple:
        """移動量 (カウント) を足し込み、整数になった分だけ送る。端数は次に持ち越す。"""
        self.ax += dx
        self.ay += dy
        ix, iy = int(self.ax), int(self.ay)
        if ix == 0 and iy == 0:
            return 0, 0
        self.ax -= ix
        self.ay -= iy
        self._send(self._mouse(ix, iy, MOUSEEVENTF_MOVE))
        return ix, iy

    def reset(self) -> None:
        self.ax = self.ay = 0.0

    def post_now(self, ix: int, iy: int) -> None:
        self._send(self._mouse(int(ix), int(iy), MOUSEEVENTF_MOVE))

    def button(self, down: bool) -> None:
        self._send(self._mouse(0, 0, MOUSEEVENTF_LEFTDOWN if down else MOUSEEVENTF_LEFTUP))

    def key(self, keycode: int, down: bool) -> None:
        """キーを押す / 離す。keycode は Mac の仮想キーコード (W = 13) のまま受け、スキャンコードに直して送る。"""
        scan = MAC_TO_SCAN.get(int(keycode))
        if scan is None:
            return
        i = INPUT(type=INPUT_KEYBOARD)
        i.u.ki = KEYBDINPUT(wVk=0, wScan=scan, dwFlags=KEYEVENTF_SCANCODE | (0 if down else KEYEVENTF_KEYUP),
                            time=0, dwExtraInfo=0)
        self._send(i)

    def cursor_visible(self) -> bool:
        """カーソルが見えているか。マイクラはゲーム中カーソルを隠し、メニューでは出す。"""
        ci = CURSORINFO()
        ci.cbSize = ctypes.sizeof(CURSORINFO)
        if not self.u.GetCursorInfo(ctypes.byref(ci)):
            return True
        return bool(ci.flags & CURSOR_SHOWING)


# ---------------------------------------------------------------------------
# 前面の窓・送り先
# ---------------------------------------------------------------------------
def _exe_of(pid: int) -> str:
    """PID の実行ファイル名 (小文字)。"""
    if pid <= 0:
        return ""
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.OpenProcess.restype = wintypes.HANDLE
    k.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    k.QueryFullProcessImageNameW.argtypes = [wintypes.HANDLE, wintypes.DWORD, wintypes.LPWSTR,
                                             ctypes.POINTER(wintypes.DWORD)]
    h = k.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
    if not h:
        return ""
    try:
        buf = ctypes.create_unicode_buffer(1024)
        n = wintypes.DWORD(1024)
        if k.QueryFullProcessImageNameW(h, 0, buf, ctypes.byref(n)):
            return os.path.basename(buf.value).lower()
        return ""
    finally:
        k.CloseHandle(h)


def front_info() -> tuple:
    """前面の窓の (タイトル, PID, 実行ファイル名)。mouse_delta.front_info の 3 つ目 (bundleID) の代わりに exe 名。"""
    try:
        u = _user32()
        hwnd = u.GetForegroundWindow()
        if not hwnd:
            return "", -1, ""
        buf = ctypes.create_unicode_buffer(512)
        u.GetWindowTextW(hwnd, buf, 512)
        pid = wintypes.DWORD(0)
        u.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        return buf.value, int(pid.value), _exe_of(int(pid.value))
    except Exception:
        return "", -1, ""


def front_app() -> str:
    return front_info()[0]


def _norm(p: str) -> str:
    return os.path.normcase(os.path.abspath(p.strip().strip('"').rstrip("\\/")))


def _game_dir_of(cmdline: list) -> Optional[str]:
    """java のコマンドラインから --gameDir の値を取り出す。"""
    for i, a in enumerate(cmdline):
        if a == "--gameDir" and i + 1 < len(cmdline):
            return cmdline[i + 1]
        if a.startswith("--gameDir="):
            return a.split("=", 1)[1]
    return None


def _java_cmdlines() -> list:
    """javaw.exe / java.exe の (PID, コマンドライン引数のリスト)。psutil があればそれ、無ければ PowerShell。"""
    try:
        import psutil
        out = []
        for p in psutil.process_iter(["pid", "name", "cmdline"]):
            if (p.info.get("name") or "").lower() in GAME_EXES:
                out.append((p.info["pid"], p.info.get("cmdline") or []))
        return out
    except ImportError:
        pass
    ps = ("Get-CimInstance Win32_Process -Filter \"Name='javaw.exe' or Name='java.exe'\" | "
          "ForEach-Object { \"$($_.ProcessId)`t$($_.CommandLine)\" }")
    try:
        r = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, text=True,
                           timeout=5.0, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except Exception:
        return []
    out = []
    for line in r.stdout.splitlines():
        if "\t" not in line:
            continue
        pid, cmd = line.split("\t", 1)
        m = re.search(r'--gameDir(?:\s+|=)("([^"]+)"|(\S+))', cmd)
        args = ["--gameDir", m.group(2) or m.group(3)] if m else []
        try:
            out.append((int(pid), args))
        except ValueError:
            pass
    return out


class Target:
    """送り先の判定 (mouse_delta.Target の Windows 版)。

    game_dir があれば、そのゲームフォルダで起動したマイクラ (javaw.exe の PID) が前面のときだけ送る。
    game_dir が空なら、前面の窓が java で、タイトルか exe 名が app_pat に合うとき (ランチャーは除く)。
    """

    def __init__(self, app_pat: str = "minecraft|java", game_dir: str = NOHA_GAME_DIR):
        self.pat = re.compile(app_pat, re.I)
        self.game_dir = _norm(game_dir) if game_dir else ""
        self._pids: set = set()
        self._t_pids = 0.0

    def game_pids(self) -> set:
        """game_dir で動いているマイクラの PID (3 秒ごとに更新)。"""
        if not self.game_dir:
            return set()
        now = time.time()
        if now - self._t_pids > 3.0:
            pids = set()
            for pid, args in _java_cmdlines():
                gd = _game_dir_of(args)
                if gd and _norm(gd) == self.game_dir:
                    pids.add(pid)
            self._pids = pids
            self._t_pids = now
        return self._pids

    def window_bounds(self) -> Optional[tuple]:
        """前面のマイクラの窓 (x, y, 幅, 高さ)。Qt の座標 (論理ピクセル) に直して返す。"""
        try:
            u = _user32()
            hwnd = u.GetForegroundWindow()
            pid = wintypes.DWORD(0)
            u.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
            ok = (int(pid.value) in self.game_pids()) if self.game_dir else (_exe_of(int(pid.value)) in GAME_EXES)
            if not ok:
                return None
            r = wintypes.RECT()
            if not u.GetWindowRect(hwnd, ctypes.byref(r)):
                return None
            try:
                scale = (u.GetDpiForWindow(hwnd) or 96) / 96.0
            except Exception:
                scale = 1.0
            return (int(r.left / scale), int(r.top / scale),
                    int((r.right - r.left) / scale), int((r.bottom - r.top) / scale))
        except Exception:
            return None

    def check(self) -> tuple:
        """(送ってよいか, 表示用の名前)"""
        title, pid, exe = front_info()
        if exe in EXCLUDE_EXES:
            return False, EXCLUDE_EXES[exe]
        name = title or exe
        if self.game_dir:
            if pid in self.game_pids():
                return True, "%s (Noha 用)" % name
            looks_mc = exe in GAME_EXES and bool(self.pat.search(title))
            return False, name + (" (別のマイクラなので送らない)" if looks_mc else "")
        return (exe in GAME_EXES and bool(self.pat.search(title + " " + exe))), name


# ---------------------------------------------------------------------------
# 声・音
# ---------------------------------------------------------------------------
_SAY_PS = r"""
Add-Type -AssemblyName System.Speech
$s = New-Object System.Speech.Synthesis.SpeechSynthesizer
try { $s.SelectVoiceByHints([System.Speech.Synthesis.VoiceGender]::NotSet, [System.Speech.Synthesis.VoiceAge]::NotSet, 0, [System.Globalization.CultureInfo]'ja-JP') } catch {}
$s.Rate = 1
$s.Speak('%s')
"""


def say(text: str) -> None:
    """日本語で読み上げる (Mac の say -v Kyoko の代わり)。待たずに戻る。"""
    script = _SAY_PS % text.replace("'", "''")
    enc = base64.b64encode(script.encode("utf-16-le")).decode("ascii")
    try:
        subprocess.Popen(["powershell", "-NoProfile", "-NonInteractive", "-EncodedCommand", enc],
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                         creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except Exception:
        pass


_OUT_CS = r"""
using System; using System.Runtime.InteropServices;
[Guid("A95664D2-9614-4F35-A746-DE8DB63617E6"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
interface IMMDeviceEnumerator { int NotImpl1(); [PreserveSig] int GetDefaultAudioEndpoint(int dataFlow, int role, out IMMDevice ppDevice); }
[Guid("D666063F-1587-4E43-81F1-B948E807363F"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
interface IMMDevice { [PreserveSig] int Activate(ref Guid iid, int ctx, IntPtr p, [MarshalAs(UnmanagedType.IUnknown)] out object o); [PreserveSig] int OpenPropertyStore(int access, out IPropertyStore ps); }
[Guid("886d8eeb-8cf2-4446-8d02-cdba1dbdcf99"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
interface IPropertyStore { int GetCount(out int c); int GetAt(int i, out PKEY k); int GetValue(ref PKEY key, out PVAR pv); }
[StructLayout(LayoutKind.Sequential)] struct PKEY { public Guid fmtid; public int pid; }
[StructLayout(LayoutKind.Explicit)] struct PVAR { [FieldOffset(0)] public short vt; [FieldOffset(8)] public IntPtr p; }
[Guid("5CDF2C82-841E-4546-9722-0CF74078229A"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
interface IAudioEndpointVolume { int f1(); int f2(); int GetChannelCount(out int c); int s1(float l, Guid g); int s2(float l, Guid g); int g1(out float l); int GetMasterVolumeLevelScalar(out float l); int a(); int b(); int c(); int d(); int SetMute(bool m, Guid g); int GetMute(out bool m); }
[ComImport, Guid("BCDE0395-E52F-467C-8E3D-C4579291692E")] class MMDeviceEnumerator { }
public static class NohaAudio { public static string Get() {
  var en = (IMMDeviceEnumerator)(new MMDeviceEnumerator()); IMMDevice dev; en.GetDefaultAudioEndpoint(0, 1, out dev);
  IPropertyStore ps; dev.OpenPropertyStore(0, out ps);
  var key = new PKEY { fmtid = new Guid("a45c254e-df1c-4efd-8020-67d146a850e0"), pid = 14 }; PVAR pv; ps.GetValue(ref key, out pv);
  Guid iid = typeof(IAudioEndpointVolume).GUID; object o; dev.Activate(ref iid, 23, IntPtr.Zero, out o);
  var v = (IAudioEndpointVolume)o; float l; bool m; v.GetMasterVolumeLevelScalar(out l); v.GetMute(out m);
  return Marshal.PtrToStringUni(pv.p) + " / 音量 " + Math.Round(l * 100) + "%" + (m ? " / ミュート中" : "");
} }
"""


def default_output_name() -> str:
    """Windows の既定の音の出力先と音量 (読むだけ。設定は変えない)。分からなければ空。1〜3 秒かかる。"""
    ps = "Add-Type -TypeDefinition @'\n%s\n'@\n[Console]::OutputEncoding=[Text.Encoding]::UTF8\n[NohaAudio]::Get()" % _OUT_CS
    enc = base64.b64encode(ps.encode("utf-16-le")).decode("ascii")
    try:
        r = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-EncodedCommand", enc],
                           capture_output=True, timeout=20, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        return r.stdout.decode("utf-8", "replace").strip().splitlines()[-1] if r.stdout.strip() else ""
    except Exception:
        return ""


def beep() -> None:
    """短い「ピッ」(Mac の afplay Tink の代わり)。待たずに戻る。"""
    def _b():
        try:
            import winsound
            winsound.Beep(1800, 90)
        except Exception:
            pass
    threading.Thread(target=_b, daemon=True).start()


# ---------------------------------------------------------------------------
# 省電力の間引きを止める (Mac の App Nap 対策の代わり)
# ---------------------------------------------------------------------------
class _PPTS(ctypes.Structure):
    _fields_ = [("Version", wintypes.ULONG), ("ControlMask", wintypes.ULONG), ("StateMask", wintypes.ULONG)]


def disable_throttling() -> object:
    """マイクラが前面のあいだ、後ろのこのプロセスのタイマーが間引かれないようにする。
    - タイマーの分解能を 1 ms に (timeBeginPeriod)
    - Windows 11 の電力調整 (EcoQoS: 実行速度とタイマー分解能の間引き) をこのプロセスだけ止める"""
    done = []
    try:
        ctypes.WinDLL("winmm").timeBeginPeriod(1)
        done.append("timer 1ms")
    except Exception:
        pass
    try:
        k = ctypes.WinDLL("kernel32", use_last_error=True)
        st = _PPTS(Version=1, ControlMask=0x1 | 0x4, StateMask=0)   # EXECUTION_SPEED | IGNORE_TIMER_RESOLUTION を「間引かない」
        k.SetProcessInformation.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
        if k.SetProcessInformation(k.GetCurrentProcess(), 4, ctypes.byref(st), ctypes.sizeof(st)):  # 4 = ProcessPowerThrottling
            done.append("EcoQoS off")
    except Exception:
        pass
    return done or None


# ---------------------------------------------------------------------------
# LSL のストリームを探す (muselsl でも BlueMuse でも)
# ---------------------------------------------------------------------------
_TYPE_ALIASES = {"EEG": ["EEG"], "GYRO": ["GYRO", "Gyroscope"], "ACC": ["ACC", "Accelerometer"]}


def resolve_stream(name: str, typ: str, timeout: float):
    """muselsl (name=Muse, type=GYRO) と BlueMuse (name=Muse-XXXX ..., type=Gyroscope) の両方を探す。
    見つからなければ空のリスト。"""
    import pylsl
    types = " or ".join("type='%s'" % t for t in _TYPE_ALIASES.get(typ, [typ]))
    pred = "(name='%s' or starts-with(name,'%s')) and (%s)" % (name, name, types)
    return pylsl.resolve_bypred(pred, 1, timeout)


# ---------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--test-spin", action="store_true")
    ap.add_argument("--front", action="store_true", help="前面の窓の判定を 10 秒表示")
    ap.add_argument("--say", default=None)
    ap.add_argument("--app", default="minecraft|java")
    ap.add_argument("--game-dir", default=NOHA_GAME_DIR, help="このゲームフォルダで動くマイクラにだけ送る (空 = 名前で判定)")
    ap.add_argument("--counts-per-deg", type=float, default=MC_COUNTS_PER_DEG)
    ap.add_argument("--wait", type=float, default=60.0)
    a = ap.parse_args()
    if not IS_WIN:
        print("これは Windows 用です (Mac は tools/mouse_delta.py)"); return 1
    if a.say:
        say(a.say); time.sleep(4); return 0
    tg = Target(a.app, a.game_dir)
    if a.front:
        print("送り先: %s" % ("ゲームフォルダ %s のマイクラ" % a.game_dir if a.game_dir else "名前が /%s/ の java" % a.app))
        for _ in range(20):
            print(front_info(), "PID(Noha 用)=%s" % sorted(tg.game_pids()), "→", tg.check(), flush=True)
            time.sleep(0.5)
        return 0
    md = MouseDelta()
    if a.selftest:
        p0 = md.cursor()
        for _ in range(20):
            md.move(3, -2)
            time.sleep(0.01)
        p1 = md.cursor()
        moved = abs(p1.x - p0.x) + abs(p1.y - p0.y)
        print("カーソル位置 前 (%.0f, %.0f) 後 (%.0f, %.0f)" % (p0.x, p0.y, p1.x, p1.y))
        print("Windows では、ゲームの外では移動量でカーソルも動きます (正常)。マイクラのゲーム中は視点だけが回ります")
        md.move(-60, 40)    # 戻す
        return 0
    if a.test_spin:
        print("送り先: %s" % ("ゲームフォルダ %s のマイクラ (PID %s)" % (a.game_dir, sorted(tg.game_pids()) or "未起動")
                              if a.game_dir else "名前が /%s/ の java" % a.app))
        print("そのマイクラが前面になるのを待ちます (最大 %.0f 秒)。ワールドに入ってください" % a.wait)
        t0 = time.time()
        while not tg.check()[0]:
            if time.time() - t0 > a.wait:
                print("時間切れ。前面:", tg.check()[1]); return 1
            time.sleep(0.3)
        print("前面:", tg.check()[1], "→ 2 秒後に回します")
        time.sleep(2.0)
        disable_throttling()
        for label, deg_x, deg_y in (("右 90°", 90, 0), ("左 90°", -90, 0), ("下 30°", 0, 30), ("上 30°", 0, -30)):
            ok, who = tg.check()
            if not ok:
                print("前面が変わったので中止:", who); return 1
            print(label, flush=True)
            n = 100
            for _ in range(n):
                md.move(deg_x * a.counts_per_deg / n, deg_y * a.counts_per_deg / n)
                time.sleep(0.01)
            time.sleep(0.8)
        print("終わり。視点が 右→元→下→元 と動けば成功")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
