"""Action execution: keyboard shortcuts, media keys, shell commands, built-in actions."""
from __future__ import annotations

import ctypes
import subprocess
import sys
import time

from pynput.keyboard import Controller as KbController, Key
from pynput.mouse import Button, Controller as MouseController

KEY_ALIASES = {
    "ctrl": Key.ctrl, "control": Key.ctrl, "alt": Key.alt, "altgr": Key.alt_gr,
    "shift": Key.shift, "win": Key.cmd, "cmd": Key.cmd, "super": Key.cmd,
    "tab": Key.tab, "enter": Key.enter, "esc": Key.esc, "escape": Key.esc,
    "space": Key.space, "backspace": Key.backspace, "delete": Key.delete,
    "up": Key.up, "down": Key.down, "left": Key.left, "right": Key.right,
    "home": Key.home, "end": Key.end, "pageup": Key.page_up, "pagedown": Key.page_down,
    "printscreen": Key.print_screen,
    "media_play_pause": Key.media_play_pause, "media_next": Key.media_next,
    "media_previous": Key.media_previous, "media_volume_up": Key.media_volume_up,
    "media_volume_down": Key.media_volume_down, "media_volume_mute": Key.media_volume_mute,
}
KEY_ALIASES.update({f"f{i}": getattr(Key, f"f{i}") for i in range(1, 21)})


def parse_combo(combo: str):
    keys = []
    for part in combo.lower().replace(" ", "").split("+"):
        if not part:
            continue
        if part in KEY_ALIASES:
            keys.append(KEY_ALIASES[part])
        elif len(part) == 1:
            keys.append(part)
        else:
            raise ValueError(f"Unknown key: '{part}' in '{combo}'")
    return keys


class Mouse:
    """Small adapter for CursorController."""
    _BTN = {"left": Button.left, "right": Button.right, "middle": Button.middle}

    def __init__(self):
        self.m = MouseController()

    def get(self):
        return self.m.position

    def move(self, x, y):
        self.m.position = (x, y)

    def press(self, b):
        self.m.press(self._BTN[b])

    def release(self, b):
        self.m.release(self._BTN[b])

    def scroll(self, ticks):
        self.m.scroll(0, ticks)


class ActionRunner:
    def __init__(self, builtins: dict | None = None, log=print):
        self.kb = KbController()
        self.builtins = builtins or {}
        self.log = log

    def press_combo(self, combo: str):
        keys = parse_combo(combo)
        for k in keys:
            self.kb.press(k)
        time.sleep(0.02)
        for k in reversed(keys):
            self.kb.release(k)

    def run(self, name: str, spec: dict):
        try:
            if "builtin" in spec:
                fn = self.builtins.get(spec["builtin"])
                if fn is None:
                    raise ValueError(f"unknown built-in action: {spec['builtin']}")
                fn()
            if "keys" in spec:
                for combo in str(spec["keys"]).split(","):  # "ctrl+c, ctrl+v" = sequence
                    self.press_combo(combo.strip())
            if "type" in spec:
                self.kb.type(str(spec["type"]))
            if "run" in spec:
                subprocess.Popen(spec["run"], shell=True)
            self.log(f"[gesture] {name} -> {spec}")
        except Exception as e:  # a failed action must never kill the main loop
            self.log(f"[action error] {name}: {e}")


def lock_workstation():
    if sys.platform == "win32":
        ctypes.windll.user32.LockWorkStation()
