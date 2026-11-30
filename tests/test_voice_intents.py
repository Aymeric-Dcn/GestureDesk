import pytest

from gesturedesk.voice.intents import Intent, number_fr, parse

APPS = {"spotify": "start spotify:", "discord": "x", "assetto corsa": "x", "chrome": "x"}


@pytest.mark.parametrize("text,n", [
    ("30", 30), ("a trente", 30), ("trente cinq", 35), ("vingt et un", 21), ("soixante dix", 70),
    ("quatre vingt", 80), ("quatre vingt dix", 90), ("cent", 100), ("cinq", 5), ("rien", None)])
def test_number_fr(text, n):
    assert number_fr(text) == n


@pytest.mark.parametrize("cmd,name,args", [
    ("", "wake_only", {}),
    ("pause", "media_pause", {}),
    ("mets pause", "media_pause", {}),
    ("reprends la musique", "media_play", {}),
    ("musique suivante", "media_next", {}),
    ("chanson précédente", "media_previous", {}),
    ("mets le volume à 30", "volume_set", {"value": 30}),
    ("volume trente-cinq", "volume_set", {"value": 35}),
    ("monte le son", "volume_change", {"delta": 10}),
    ("baisse le son de 20", "volume_change", {"delta": -20}),
    ("coupe le son", "mute", {"on": True}),
    ("remets le son", "mute", {"on": False}),
    ("mets le casque", "audio_device", {"label": "headset"}),
    ("passe sur les AirPods", "audio_device", {"label": "airpods"}),
    ("son sur les enceintes", "audio_device", {"label": "none"}),
    ("ouvre Spotify", "open_app", {"app": "spotify"}),
    ("lance assetto corsa", "open_app", {"app": "assetto corsa"}),
    ("ouvre Photoshop", "unknown_app", {"app": "photoshop"}),
    ("verrouille l'ordi", "lock", {}),
    ("quelle heure il est", "time", {}),
    ("fais une capture d'écran", "screenshot", {}),
    ("active les gestes", "gestures", {"on": True}),
    ("désactive les gestes", "gestures", {"on": False}),
    ("raconte-moi une blague", "unknown", {"text": "raconte-moi une blague"}),
])
def test_parse(cmd, name, args):
    assert parse(cmd, apps=APPS) == Intent(name, args)
