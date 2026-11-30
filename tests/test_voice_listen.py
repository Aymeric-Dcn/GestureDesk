from gesturedesk.voice.listen import FRAME_BYTES, Segmenter


def frames(pattern):
    """'s' = speech frame, '.' = silence frame (30 ms each); each frame carries its index."""
    return [(i.to_bytes(2, "little") * (FRAME_BYTES // 2), c == "s") for i, c in enumerate(pattern)]


def run(pattern, **kw):
    seg, outs = Segmenter(**kw), []
    for f, sp in frames(pattern):
        out = seg.feed(f, sp)
        if out:
            outs.append(out)
    return outs


def test_one_sentence_with_preroll_and_end_silence():
    pattern = "." * 20 + "s" * 30 + "." * 30
    (out,) = run(pattern)
    n = len(out) // FRAME_BYTES
    first = int.from_bytes(out[:2], "little")
    assert first < 20 and 20 - first >= 5               # keeps ~300 ms before the speech started
    assert n >= 30 + 23                                  # whole speech + ~700 ms of silence


def test_short_noise_ignored():
    assert run("." * 10 + "sss" + "." * 40) == []        # 90 ms click: under min 400 ms


def test_two_sentences():
    assert len(run(("." * 10 + "s" * 25 + "." * 30) * 2)) == 2


def test_long_speech_is_cut():
    assert len(run("s" * 500, max_ms=6000)) >= 2
