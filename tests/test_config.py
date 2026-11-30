"""The shipped config must load with the strict loader and contain what the app reads."""
import pytest
import yaml

from gesturedesk.config import load_config
from gesturedesk.models import ROOT


def test_repo_config_has_no_duplicate_keys():
    cfg = load_config(ROOT / "config.yaml")
    assert cfg["cursor"]["mode"] == "absolute" and cfg["cursor"]["anchor"] == "tip"
    assert {"swipe_dist", "cooldown"} <= set(cfg["gestures"])
    assert {"width", "height", "process_width"} <= set(cfg["camera"])


def test_duplicate_section_is_an_error(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("cursor:\n  mode: absolute\nhand: {}\ncursor:\n  mode: relative\n", encoding="utf-8")
    with pytest.raises(yaml.YAMLError, match="duplicate key 'cursor'.*line 4.*line 1"):
        load_config(p)


def test_voice_config_apps_are_reachable_by_voice():
    from gesturedesk.voice.intents import parse
    cfg = load_config(ROOT / "config.yaml")["voice"]
    assert cfg["wake"] == "jarvis"
    for app in cfg["apps"]:
        it = parse(f"ouvre {app}", apps=cfg["apps"])
        assert it.name == "open_app" and it.args["app"] == app, app
