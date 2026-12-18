"""Reserve only F8, only while a turn is executing. Never monitor keyboard input."""

import ctypes as C
from ctypes import wintypes as W
import sys
import threading


class StopKey:
    def __init__(self, cancel):
        self.cancel = cancel
        self.ready = threading.Event()
        self.closed = threading.Event()
        self.registered = False

    def start(self):
        if sys.platform != "win32":
            return False
        threading.Thread(target=self._listen, daemon=True).start()
        self.ready.wait(.5)
        if not self.registered:
            self.close()
        return self.registered

    def _listen(self):
        u = C.WinDLL("user32", use_last_error=True)
        hotkey, no_repeat, f8 = 0x312, 0x4000, 0x77
        self.registered = bool(u.RegisterHotKey(None, 1, no_repeat, f8))
        self.ready.set()
        if not self.registered:
            return
        try:
            message = W.MSG()
            while not self.closed.wait(.02):
                if u.PeekMessageW(C.byref(message), None, hotkey, hotkey, 1):
                    self.cancel.set()
                    return
        finally:
            u.UnregisterHotKey(None, 1)

    def close(self):
        self.closed.set()
