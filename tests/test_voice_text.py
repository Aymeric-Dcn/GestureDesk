from gesturedesk.voice.text import find_wake, normalize


def test_normalize():
    assert normalize("Jarvis, mets l'écran à 30 % !") == "jarvis mets l ecran a 30 %"


def test_wake_word_variants():
    for t in ["Jarvis, pause.", "jarvis pause", "Jarvice pause", "Jervis pause", "J'arvis, pause",
              "Hey Jarvis pause", "OK Jarvis, pause", "Jarvis... pause"]:
        assert find_wake(t) == "pause", t


def test_wake_word_alone():
    assert find_wake("Jarvis ?") == ""


def test_no_wake_word():
    for t in ["Mets pause", "J'ai parlé à Jarvis hier soir", "Jardin", "Java c'est nul", "Service"]:
        assert find_wake(t) is None, t
