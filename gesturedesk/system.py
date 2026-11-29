"""Small Windows system helpers: DPI, screen size, foreground app."""
from __future__ import annotations

import ctypes
import sys
from ctypes import wintypes

IS_WIN = sys.platform == "win32"


def make_dpi_aware():
    """Without this, with 125/150 % Windows scaling the cursor never reaches the screen edges."""
    if not IS_WIN:
        return
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass


def screen_size():
    if IS_WIN:
        u = ctypes.windll.user32
        return u.GetSystemMetrics(0), u.GetSystemMetrics(1)
    try:
        import tkinter
        r = tkinter.Tk()
        r.withdraw()
        s = r.winfo_screenwidth(), r.winfo_screenheight()
        r.destroy()
        return s
    except Exception:
        return 1920, 1080


def foreground_exe() -> str | None:
    """Executable name of the active window (e.g. 'chrome.exe'), or None."""
    if not IS_WIN:
        return None
    try:
        import psutil
        hwnd = ctypes.windll.user32.GetForegroundWindow()
        pid = wintypes.DWORD()
        ctypes.windll.user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        return psutil.Process(pid.value).name()
    except Exception:
        return None
