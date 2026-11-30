"""python -m gesturedesk [run|calibrate|devices|bt] [--config path.yaml]

    bt connect AirPods      connect a paired Bluetooth audio device (test)
    bt disconnect AirPods   disconnect it
"""
import argparse
from pathlib import Path

import yaml

from .models import ROOT, ensure_models


def load_config(path):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def main():
    ap = argparse.ArgumentParser(prog="gesturedesk", description="Control your PC with your webcam")
    ap.add_argument("command", nargs="?", default="run", choices=["run", "calibrate", "devices", "bt"])
    ap.add_argument("args", nargs="*", help="for bt: connect|disconnect NAME")
    ap.add_argument("--config", default=str(ROOT / "config.yaml"))
    args = ap.parse_args()
    cfg = load_config(Path(args.config))

    if args.command == "devices":
        from . import audio_win
        for title, flow in (("outputs", audio_win.E_RENDER), ("microphones", audio_win.E_CAPTURE)):
            print(f"\nActive {title}:")
            for _, name in audio_win.list_devices(flow):
                print("  -", name)
            inactive = audio_win.list_inactive_devices(flow)
            if inactive:
                print(f"Disconnected {title} (paired Bluetooth devices, can be connected automatically):")
                for name, state in inactive:
                    print(f"  - {name}  [{state}]")
        return

    if args.command == "bt":
        from . import audio_win
        if len(args.args) != 2 or args.args[0] not in ("connect", "disconnect"):
            ap.error("usage: bt connect|disconnect NAME")
        action, name = args.args
        exclude = cfg["audio"].get("exclude", [])
        if action == "connect":
            dev = audio_win.bt_connect(name, exclude)
            if not dev:
                raise SystemExit(f"No known audio device contains '{name}'")
            print(f"Connecting {dev}…")
            found = audio_win.wait_active(name, exclude=exclude, timeout=15)
            print(f"Connected: {found[1]}" if found else "Still not active after 15 s (connected to the phone?)")
        else:
            dev = audio_win.bt_disconnect(name, exclude)
            print(f"Disconnected: {dev}" if dev else f"No known audio device contains '{name}'")
        return

    paths = ensure_models()
    if args.command == "calibrate":
        from .app import calibrate
        calibrate(cfg, paths)
    else:
        from .app import App
        App(cfg, paths).run()


if __name__ == "__main__":
    main()
