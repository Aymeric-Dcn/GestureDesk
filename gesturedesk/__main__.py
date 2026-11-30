"""python -m gesturedesk [run|calibrate|devices|bt] [--config path.yaml]

    bt connect AirPods      connect a paired Bluetooth audio device (test)
    bt disconnect AirPods   disconnect it
    --record session.csv    record the session (hand landmarks, modes, cursor) for tuning
    replay session.csv      stats of a recorded session with the current config
    camtest                 raw webcam frame rate per resolution / format (no processing)
"""
import argparse
from pathlib import Path

from .config import load_config
from .models import ROOT, ensure_models


def main():
    ap = argparse.ArgumentParser(prog="gesturedesk", description="Control your PC with your webcam")
    ap.add_argument("command", nargs="?", default="run", choices=["run", "calibrate", "devices", "bt", "replay", "camtest"])
    ap.add_argument("args", nargs="*", help="bt: connect|disconnect NAME — replay: FILE.csv")
    ap.add_argument("--record", metavar="FILE.csv", help="record the session for tuning")
    ap.add_argument("--config", default=str(ROOT / "config.yaml"))
    args = ap.parse_args()
    cfg = load_config(Path(args.config))
    if args.record:
        cfg["record"] = args.record

    if args.command == "camtest":
        from .camtest import run
        run(cfg["camera"]["index"])
        return

    if args.command == "replay":
        from .replay import cursor_kwargs_from_config, load, summarize
        if len(args.args) != 1:
            ap.error("usage: replay FILE.csv")
        stats = summarize(load(args.args[0]), cursor_kwargs_from_config(cfg["cursor"]))
        for k, v in stats.items():
            print(f"{k:>22}: {v}")
        return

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
