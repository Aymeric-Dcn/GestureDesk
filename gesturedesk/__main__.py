"""python -m gesturedesk [run|calibrate|devices] [--config path.yaml]"""
import argparse
from pathlib import Path

import yaml

from .models import ROOT, ensure_models


def load_config(path):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def main():
    ap = argparse.ArgumentParser(prog="gesturedesk", description="Control your PC with your webcam")
    ap.add_argument("command", nargs="?", default="run", choices=["run", "calibrate", "devices"])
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
                print(f"Known but inactive {title} (paired Bluetooth devices show up here):")
                for name, state in inactive:
                    print(f"  - {name}  [{state}]")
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
