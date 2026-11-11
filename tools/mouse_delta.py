"""macOS に「マウスが動いた量」だけを送る (カーソルの位置は動かさない)。

マイクラ (Java 版) は遊んでいる間カーソルを隠して固定し、マウスの移動量 (delta) だけを読む。
ふつうの自動操作 (「カーソルをこの位置へ」) では視点が回らないので、
今のカーソル位置のまま移動量の欄だけを埋めたイベントを送る。
メニューや他のアプリは位置を見るので、このイベントでは何も起きない。

送るにはアクセシビリティの許可が要る (起動元のアプリに付く。Claude Code からなら許可済み)。

  python tools/mouse_delta.py --selftest     # 小さな移動量を送り、カーソル位置が変わらないことを確かめる (マウスに触らずに)
  python tools/mouse_delta.py --test-spin    # マイクラが前面になったら 右 90° → 左 90° → 下 30° → 上 30° 回す
"""
from __future__ import annotations

import argparse
import ctypes
import re
import subprocess
import time
from pathlib import Path
from typing import Optional

_AS = "/System/Library/Frameworks/ApplicationServices.framework/ApplicationServices"
_CF = "/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation"
kCGEventMouseMoved = 5
kCGEventLeftMouseDown = 1
kCGEventLeftMouseUp = 2
kCGMouseEventDeltaX = 4
kCGMouseEventDeltaY = 5
TAPS = {"hid": 0, "session": 1}

# マイクラの感度 100% (既定) では 1 カウント = 0.15°。感度を変えたら --counts-per-deg で合わせる
MC_COUNTS_PER_DEG = 1 / 0.15
# 名前に Minecraft が入るが、送る相手ではないアプリ (送り先の判定から外す)
EXCLUDE_BUNDLES = {"com.mojang.minecraftlauncher": "マイクラのランチャー (送らない)"}
# Noha 専用のゲームフォルダ (ランチャーの起動構成「Noha 脳波操作 1.20.4」)。ほかの用途のマイクラとぶつけない
NOHA_GAME_DIR = str(Path(__file__).resolve().parent.parent.parent / "minecraft")


class CGPoint(ctypes.Structure):
    _fields_ = [("x", ctypes.c_double), ("y", ctypes.c_double)]


class MouseDelta:
    def __init__(self, tap: str = "hid"):
        cg = ctypes.cdll.LoadLibrary(_AS)
        cf = ctypes.cdll.LoadLibrary(_CF)
        cg.AXIsProcessTrusted.restype = ctypes.c_bool
        cg.CGEventCreate.restype = ctypes.c_void_p
        cg.CGEventCreate.argtypes = [ctypes.c_void_p]
        cg.CGEventGetLocation.restype = CGPoint
        cg.CGEventGetLocation.argtypes = [ctypes.c_void_p]
        cg.CGEventCreateMouseEvent.restype = ctypes.c_void_p
        cg.CGEventCreateMouseEvent.argtypes = [ctypes.c_void_p, ctypes.c_uint32, CGPoint, ctypes.c_uint32]
        cg.CGEventSetIntegerValueField.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int64]
        cg.CGEventPost.argtypes = [ctypes.c_uint32, ctypes.c_void_p]
        cg.CGCursorIsVisible.restype = ctypes.c_bool
        cg.CGEventCreateKeyboardEvent.restype = ctypes.c_void_p
        cg.CGEventCreateKeyboardEvent.argtypes = [ctypes.c_void_p, ctypes.c_uint16, ctypes.c_bool]
        cf.CFRelease.argtypes = [ctypes.c_void_p]
        self.cg, self.cf = cg, cf
        self.tap = TAPS[tap]
        self.ax = 0.0
        self.ay = 0.0

    def trusted(self) -> bool:
        return bool(self.cg.AXIsProcessTrusted())

    def cursor(self) -> CGPoint:
        e = self.cg.CGEventCreate(None)
        p = self.cg.CGEventGetLocation(e)
        self.cf.CFRelease(e)
        return p

    def move(self, dx: float, dy: float) -> tuple:
        """移動量 (カウント) を足し込み、整数になった分だけ送る。端数は次に持ち越す。"""
        self.ax += dx
        self.ay += dy
        ix, iy = int(self.ax), int(self.ay)
        if ix == 0 and iy == 0:
            return 0, 0
        self.ax -= ix
        self.ay -= iy
        e = self.cg.CGEventCreateMouseEvent(None, kCGEventMouseMoved, self.cursor(), 0)
        self.cg.CGEventSetIntegerValueField(e, kCGMouseEventDeltaX, ix)
        self.cg.CGEventSetIntegerValueField(e, kCGMouseEventDeltaY, iy)
        self.cg.CGEventPost(self.tap, e)
        self.cf.CFRelease(e)
        return ix, iy

    def reset(self) -> None:
        self.ax = self.ay = 0.0

    def post_now(self, ix: int, iy: int) -> None:
        """端数の持ち越しなしで、移動量をそのまま 1 回送る。"""
        e = self.cg.CGEventCreateMouseEvent(None, kCGEventMouseMoved, self.cursor(), 0)
        self.cg.CGEventSetIntegerValueField(e, kCGMouseEventDeltaX, int(ix))
        self.cg.CGEventSetIntegerValueField(e, kCGMouseEventDeltaY, int(iy))
        self.cg.CGEventPost(self.tap, e)
        self.cf.CFRelease(e)

    def button(self, down: bool) -> None:
        """左ボタンを押す / 離す (今のカーソル位置で)。ゲーム中はカーソルが窓の中央に固定されている。"""
        e = self.cg.CGEventCreateMouseEvent(None, kCGEventLeftMouseDown if down else kCGEventLeftMouseUp,
                                            self.cursor(), 0)
        self.cg.CGEventPost(self.tap, e)
        self.cf.CFRelease(e)

    def key(self, keycode: int, down: bool) -> None:
        """キーを押す / 離す (macOS の仮想キーコード。W = 13)。前面のアプリに届く。"""
        e = self.cg.CGEventCreateKeyboardEvent(None, keycode, down)
        self.cg.CGEventPost(self.tap, e)
        self.cf.CFRelease(e)

    def cursor_visible(self) -> bool:
        """カーソルが見えているか。マイクラはゲーム中カーソルを隠し、メニューでは出す。"""
        return bool(self.cg.CGCursorIsVisible())


def front_info() -> tuple:
    """前面のアプリの (名前, PID, bundleID)。取れなければ ("", -1, "")。"""
    try:
        out = subprocess.run(["sh", "-c", 'lsappinfo info "$(lsappinfo front)"'],
                             capture_output=True, text=True, timeout=1.0).stdout
    except Exception:
        return "", -1, ""
    m = re.search(r'"([^"]*)"', out)
    p = re.search(r"\bpid = (\d+)", out)
    b = re.search(r'bundleID="([^"]*)"', out)
    return (m.group(1) if m else ""), (int(p.group(1)) if p else -1), (b.group(1) if b else "")


def front_app() -> str:
    return front_info()[0]


class Target:
    """送り先の判定。

    game_dir があれば、そのゲームフォルダで起動したマイクラ (の PID) が前面のときだけ送る。
    ほかの用途で同時に動いているマイクラ (別のゲームフォルダ) には送らない。
    game_dir が空なら、アプリ名が app_pat に合うとき (ランチャーは除く)。
    """

    def __init__(self, app_pat: str = "minecraft|java", game_dir: str = NOHA_GAME_DIR):
        self.pat = re.compile(app_pat, re.I)
        self.game_dir = game_dir
        self._re_dir = re.compile(r"--gameDir[ =]%s(\s|$)" % re.escape(game_dir.rstrip("/"))) if game_dir else None
        self._pids: set = set()
        self._t_pids = 0.0

    def game_pids(self) -> set:
        """game_dir で動いているマイクラの PID (3 秒ごとに ps で更新)。"""
        if self._re_dir is None:
            return set()
        now = time.time()
        if now - self._t_pids > 3.0:
            try:
                out = subprocess.run(["ps", "-axww", "-o", "pid=,command="], capture_output=True, text=True,
                                     timeout=2.0).stdout
                self._pids = {int(l.split(None, 1)[0]) for l in out.splitlines() if self._re_dir.search(l)}
            except Exception:
                pass
            self._t_pids = now
        return self._pids

    def window_bounds(self) -> Optional[tuple]:
        """送り先のマイクラの窓 (x, y, 幅, 高さ) [ポイント]。取れなければ None。"""
        pids = sorted(self.game_pids())
        if not pids:
            return None
        try:
            out = subprocess.run(["osascript", "-e", 'tell application "System Events" to tell (first process whose '
                                  'unix id is %d) to get {position, size} of window 1' % pids[0]],
                                 capture_output=True, text=True, timeout=2.0).stdout
            v = [int(x) for x in re.findall(r"-?\d+", out)]
            return tuple(v[:4]) if len(v) >= 4 else None
        except Exception:
            return None

    def check(self) -> tuple:
        """(送ってよいか, 表示用の名前)"""
        name, pid, bundle = front_info()
        if bundle in EXCLUDE_BUNDLES:
            return False, EXCLUDE_BUNDLES[bundle]
        if self._re_dir is not None:
            if pid in self.game_pids():
                return True, "%s (Noha 用)" % name
            return False, name + (" (別のマイクラなので送らない)" if self.pat.search(name) else "")
        return bool(self.pat.search(name)), name


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--test-spin", action="store_true")
    ap.add_argument("--app", default="minecraft|java", help="--game-dir を空にしたとき: この名前 (正規表現) のアプリにだけ送る")
    ap.add_argument("--game-dir", default=NOHA_GAME_DIR, help="このゲームフォルダで動くマイクラにだけ送る (空 = 名前で判定)")
    ap.add_argument("--tap", choices=list(TAPS), default="hid")
    ap.add_argument("--counts-per-deg", type=float, default=MC_COUNTS_PER_DEG)
    ap.add_argument("--wait", type=float, default=60.0, help="前面になるのを待つ秒")
    a = ap.parse_args()
    md = MouseDelta(a.tap)
    print("アクセシビリティ許可:", "あり" if md.trusted() else "なし (送っても無視される)")
    if a.selftest:
        p0 = md.cursor()
        for _ in range(20):
            md.move(3, -2)
            time.sleep(0.01)
        p1 = md.cursor()
        moved = abs(p1.x - p0.x) + abs(p1.y - p0.y)
        print("カーソル位置 前 (%.1f, %.1f) 後 (%.1f, %.1f) → %s" % (
            p0.x, p0.y, p1.x, p1.y, "動いていない (OK)" if moved < 0.5 else "動いた (要確認)"))
        return 0 if moved < 0.5 else 1
    if a.test_spin:
        tg = Target(a.app, a.game_dir)
        print("送り先: %s" % ("ゲームフォルダ %s のマイクラ (PID %s)" % (a.game_dir, sorted(tg.game_pids()) or "未起動")
                              if a.game_dir else "名前が /%s/ のアプリ" % a.app))
        print("そのマイクラが前面になるのを待ちます (最大 %.0f 秒)。ワールドに入ってください" % a.wait)
        t0 = time.time()
        while not tg.check()[0]:
            if time.time() - t0 > a.wait:
                print("時間切れ。前面:", tg.check()[1])
                return 1
            time.sleep(0.3)
        print("前面:", tg.check()[1], "→ 2 秒後に回します")
        time.sleep(2.0)
        for label, deg_x, deg_y in (("右 90°", 90, 0), ("左 90°", -90, 0), ("下 30°", 0, 30), ("上 30°", 0, -30)):
            ok, who = tg.check()
            if not ok:
                print("前面が変わったので中止:", who)
                return 1
            print(label, flush=True)
            n = 100
            for _ in range(n):  # 1 秒かけて回す
                md.move(deg_x * a.counts_per_deg / n, deg_y * a.counts_per_deg / n)
                time.sleep(0.01)
            time.sleep(0.8)
        print("終わり。視点が 右→元→下→元 と動けば成功")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
