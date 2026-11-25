"""本人が押しているマイクラのキー (W A S D Space と左クリック) と、操作用のホットキーを見る。

キーロガーではない: 見るのは下の 6 つと F7/F9/F10 だけで、ほかのキーは覚えも書きもしない。
どのアプリが前面でも届くが、学習に使うかどうかは呼ぶ側 (neuro_play.py) が「Noha 用のマイクラが前面で、
ゲーム中」のときだけに絞る。

  Windows: 低レベルフック (WH_KEYBOARD_LL / WH_MOUSE_LL) を専用のスレッドで張る。
           プログラムが送ったキー (gyro_look.py や、この脳波操作自身) には「送られた」印が付くので、教師に混ぜない。
  macOS  : 0.02 秒ごとにキーの状態を読む (CGEventSourceKeyState)。自分で送っているキーは呼ぶ側が除く。

  python tools/key_watch.py      # 15 秒、押したものを表示する (確認用)
"""
from __future__ import annotations

import sys
import threading
import time
from typing import Callable, Dict, Optional

WATCH = ["W", "A", "S", "D", "Space", "LMB"]
HOTKEYS = ["F7", "F9", "F10"]

# Windows の仮想キーコード
WIN_VK = {"W": 0x57, "A": 0x41, "S": 0x53, "D": 0x44, "Space": 0x20, "F7": 0x76, "F9": 0x78, "F10": 0x79}
# macOS の仮想キーコード
MAC_VK = {"W": 13, "A": 0, "S": 1, "D": 2, "Space": 49, "F7": 98, "F9": 101, "F10": 109}


class KeyWatch:
    """state[k] = 本人が押しているか。on_hotkey(name) はホットキーが押された時 (別スレッドから呼ばれる)。"""

    def __init__(self, on_hotkey: Optional[Callable[[str], None]] = None, swallow_hotkeys: bool = True):
        self.state: Dict[str, bool] = {k: False for k in WATCH}
        self.injected: Dict[str, bool] = {k: False for k in WATCH}   # 送られたキーで押されているか (表示用)
        self.on_hotkey = on_hotkey
        self.swallow = swallow_hotkeys
        self.lock = threading.Lock()
        self.ok = False
        self.err = ""
        self._stop = False
        self._mask: set = set()       # macOS: 自分で送っているキー (本人の分と区別できないので除く)
        if sys.platform == "win32":
            self._th = threading.Thread(target=self._win_loop, daemon=True, name="key_watch")
        else:
            self._th = threading.Thread(target=self._mac_loop, daemon=True, name="key_watch")
        self._th.start()

    def snapshot(self) -> Dict[str, bool]:
        with self.lock:
            return dict(self.state)

    def set_mask(self, keys: set) -> None:
        self._mask = set(keys)

    def _set(self, k: str, down: bool, injected: bool) -> None:
        with self.lock:
            if injected:
                self.injected[k] = down
            else:
                self.state[k] = down

    def _hot(self, name: str) -> None:
        if self.on_hotkey:
            try:
                self.on_hotkey(name)
            except Exception as e:
                print("hotkey error:", e, flush=True)

    # ------------------------------------------------------------------
    def _win_loop(self) -> None:
        import ctypes
        from ctypes import wintypes
        try:
            u = ctypes.WinDLL("user32", use_last_error=True)
            k = ctypes.WinDLL("kernel32", use_last_error=True)
            LRESULT = ctypes.c_ssize_t
            HOOKPROC = ctypes.WINFUNCTYPE(LRESULT, ctypes.c_int, wintypes.WPARAM, wintypes.LPARAM)

            class KBD(ctypes.Structure):
                _fields_ = [("vkCode", wintypes.DWORD), ("scanCode", wintypes.DWORD), ("flags", wintypes.DWORD),
                            ("time", wintypes.DWORD), ("dwExtraInfo", ctypes.c_size_t)]

            class MSL(ctypes.Structure):
                _fields_ = [("pt", wintypes.POINT), ("mouseData", wintypes.DWORD), ("flags", wintypes.DWORD),
                            ("time", wintypes.DWORD), ("dwExtraInfo", ctypes.c_size_t)]

            u.SetWindowsHookExW.argtypes = [ctypes.c_int, HOOKPROC, wintypes.HINSTANCE, wintypes.DWORD]
            u.SetWindowsHookExW.restype = wintypes.HHOOK
            u.CallNextHookEx.argtypes = [wintypes.HHOOK, ctypes.c_int, wintypes.WPARAM, wintypes.LPARAM]
            u.CallNextHookEx.restype = LRESULT
            u.UnhookWindowsHookEx.argtypes = [wintypes.HHOOK]
            k.GetModuleHandleW.argtypes = [wintypes.LPCWSTR]
            k.GetModuleHandleW.restype = wintypes.HMODULE
            vk2name = {v: n for n, v in WIN_VK.items()}
            WM_KEYDOWN, WM_KEYUP, WM_SYSKEYDOWN, WM_SYSKEYUP = 0x100, 0x101, 0x104, 0x105
            WM_LBUTTONDOWN, WM_LBUTTONUP = 0x201, 0x202

            def kb(n, wp, lp):
                if n == 0:
                    s = ctypes.cast(lp, ctypes.POINTER(KBD)).contents
                    name = vk2name.get(int(s.vkCode))
                    if name:
                        inj = bool(s.flags & 0x10)          # LLKHF_INJECTED
                        down = wp in (WM_KEYDOWN, WM_SYSKEYDOWN)
                        if name in HOTKEYS:
                            if not inj:
                                if down:
                                    self._hot(name)
                                if self.swallow:
                                    return 1
                        elif wp in (WM_KEYDOWN, WM_SYSKEYDOWN, WM_KEYUP, WM_SYSKEYUP):
                            self._set(name, down, inj)
                return u.CallNextHookEx(None, n, wp, lp)

            def ms(n, wp, lp):
                if n == 0 and wp in (WM_LBUTTONDOWN, WM_LBUTTONUP):
                    s = ctypes.cast(lp, ctypes.POINTER(MSL)).contents
                    self._set("LMB", wp == WM_LBUTTONDOWN, bool(s.flags & 0x01))   # LLMHF_INJECTED
                return u.CallNextHookEx(None, n, wp, lp)

            self._kb_proc, self._ms_proc = HOOKPROC(kb), HOOKPROC(ms)     # 参照を持ち続ける
            mod = k.GetModuleHandleW(None)
            h1 = u.SetWindowsHookExW(13, self._kb_proc, mod, 0)          # WH_KEYBOARD_LL
            h2 = u.SetWindowsHookExW(14, self._ms_proc, mod, 0)          # WH_MOUSE_LL
            if not h1 or not h2:
                raise OSError("SetWindowsHookEx に失敗 (error %d)" % ctypes.get_last_error())
            self.ok = True
            msg = wintypes.MSG()
            while not self._stop and u.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
                u.TranslateMessage(ctypes.byref(msg)); u.DispatchMessageW(ctypes.byref(msg))
            u.UnhookWindowsHookEx(h1); u.UnhookWindowsHookEx(h2)
        except Exception as e:
            self.err = str(e)
            print("キーを見られません:", e, flush=True)

    def _mac_loop(self) -> None:
        import ctypes
        import ctypes.util
        try:
            cg = ctypes.cdll.LoadLibrary(ctypes.util.find_library("ApplicationServices"))
            cg.CGEventSourceKeyState.argtypes = [ctypes.c_int32, ctypes.c_uint16]
            cg.CGEventSourceKeyState.restype = ctypes.c_bool
            cg.CGEventSourceButtonState.argtypes = [ctypes.c_int32, ctypes.c_uint32]
            cg.CGEventSourceButtonState.restype = ctypes.c_bool
            self.ok = True
            prev = {h: False for h in HOTKEYS}
            while not self._stop:
                for n in WATCH:
                    if n == "LMB":
                        d = bool(cg.CGEventSourceButtonState(1, 0))
                    else:
                        d = bool(cg.CGEventSourceKeyState(1, MAC_VK[n]))
                    self._set(n, d and n not in self._mask, False)
                for h in HOTKEYS:
                    d = bool(cg.CGEventSourceKeyState(1, MAC_VK[h]))
                    if d and not prev[h]:
                        self._hot(h)
                    prev[h] = d
                time.sleep(0.02)
        except Exception as e:
            self.err = str(e)
            print("キーを見られません:", e, flush=True)

    def stop(self) -> None:
        self._stop = True
        if sys.platform == "win32" and self._th.is_alive():
            import ctypes
            ctypes.windll.user32.PostThreadMessageW(self._th.native_id, 0x0012, 0, 0)   # WM_QUIT


if __name__ == "__main__":
    kw = KeyWatch(on_hotkey=lambda h: print("HOTKEY", h, flush=True), swallow_hotkeys=False)
    t0 = time.time(); last = None
    while time.time() - t0 < 15:
        s = kw.snapshot()
        on = [k for k, v in s.items() if v]
        if on != last:
            print("%.2f 本人: %s  送られた: %s" % (time.time() - t0, on, [k for k, v in kw.injected.items() if v]), flush=True)
            last = on
        time.sleep(0.02)
    kw.stop()
    print("ok" if kw.ok else "NG " + kw.err)
