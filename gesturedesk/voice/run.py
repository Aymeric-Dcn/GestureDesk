"""Starts the voice assistant (used by the app, and by `listen` / `jarvis`)."""
from __future__ import annotations

import threading


def start_voice(vcfg: dict, log=print, runner=None, switcher=None, hooks=None, dry_run=False):
    """Loads Whisper, opens the microphone and runs the loop in a background thread.
    Returns the stop Event. Raises ImportError if the voice packages aren't installed."""
    from .assistant import Assistant, run_loop
    from .listen import Listener
    from .stt import Transcriber
    from .tts import Speaker, beep

    backend = None
    try:
        from .. import audio_win as backend
    except ImportError:
        pass
    listener = Listener(aggressiveness=int(vcfg.get("vad", 2)))
    speaker = Speaker(listener, log=log, enabled=bool(vcfg.get("speak", True)) and not dry_run)
    assistant = Assistant(vcfg, speaker, backend=backend, runner=runner, switcher=switcher,
                          hooks=hooks, log=log, beep=beep)
    if dry_run:  # listen: show what is heard / understood, do nothing
        assistant.execute = lambda it: log(f"[listen] would do: {it.name} {it.args or ''}")
    transcriber = Transcriber(vcfg.get("model", "large-v3-turbo"), vcfg.get("device", "auto"),
                              vcfg.get("language", "fr"), log=log)
    listener.start()
    stop = threading.Event()
    threading.Thread(target=run_loop, args=(assistant, listener, transcriber, log, stop),
                     daemon=True, name="voice").start()
    log(f"[voice] listening — say \"{vcfg.get('wake', 'jarvis').capitalize()}, ...\"")
    return stop
