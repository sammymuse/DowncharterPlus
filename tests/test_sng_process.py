"""SNG in-place difficulty processing: MIDI and Clone Hero .chart inputs."""
import shutil
import threading

import mido
import pytest

from downcharter import processor, sng
from downcharter.midi_utils import AbsEvent


def _midi_bytes():
    mid = mido.MidiFile(ticks_per_beat=480)
    for name, pitches in (("PART GUITAR", (60, 72, 84, 96)),
                          ("PART DRUMS", (60, 72, 84, 96))):
        tr = mido.MidiTrack()
        mid.tracks.append(tr)
        tr.append(mido.MetaMessage("track_name", name=name, time=0))
        for pitch in pitches:
            tr.append(mido.Message("note_on", note=pitch, velocity=100, time=0))
            tr.append(mido.Message("note_off", note=pitch, velocity=0, time=30))
        tr.append(mido.MetaMessage("end_of_track", time=0))
    import io
    out = io.BytesIO()
    mid.save(file=out)
    return out.getvalue()


def _expert_only_midi_bytes():
    mid = mido.MidiFile(ticks_per_beat=480)
    for name in ("PART GUITAR", "PART DRUMS"):
        tr = mido.MidiTrack()
        mid.tracks.append(tr)
        tr.append(mido.MetaMessage("track_name", name=name, time=0))
        previous = 0
        for i in range(24):
            tick = i * 240
            tr.append(mido.Message("note_on", note=96 + i % 4, velocity=100,
                                   time=tick - previous))
            tr.append(mido.Message("note_off", note=96 + i % 4, velocity=0, time=120))
            previous = tick + 120
        tr.append(mido.MetaMessage("end_of_track", time=0))
    import io
    out = io.BytesIO()
    mid.save(file=out)
    return out.getvalue()


def _midi_with_authored_easy():
    mid = mido.MidiFile(ticks_per_beat=480)
    for name in ("PART GUITAR", "PART DRUMS"):
        tr = mido.MidiTrack()
        mid.tracks.append(tr)
        tr.append(mido.MetaMessage("track_name", name=name, time=0))
        previous = 0
        absolute_events = [(i * 240, 96 + i % 4, True) for i in range(24)]
        absolute_events += [(10000, 60, True), (10020, 60, False)]
        absolute_events += [(tick + 120, pitch, False)
                            for tick, pitch, on in absolute_events if on and tick < 5000]
        absolute_events.sort()
        for tick, pitch, on in absolute_events:
            tr.append(mido.Message("note_on" if on else "note_off", note=pitch,
                                   velocity=100 if on else 0, time=tick - previous))
            previous = tick
        tr.append(mido.MetaMessage("end_of_track", time=0))
    import io
    out = io.BytesIO()
    mid.save(file=out)
    return out.getvalue()


def _write_notes(path, tpb, tracks):
    """Write tracks as (name, [(start_tick, end_tick, pitch), ...])."""
    mid = mido.MidiFile(ticks_per_beat=tpb)
    for name, notes in tracks:
        tr = mido.MidiTrack()
        mid.tracks.append(tr)
        tr.append(mido.MetaMessage("track_name", name=name, time=0))
        events = []
        for start, end, pitch in notes:
            events.extend(((start, 1, pitch), (end, 0, pitch)))
        previous = 0
        for tick, on, pitch in sorted(events):
            tr.append(mido.Message("note_on" if on else "note_off", note=pitch,
                                   velocity=100 if on else 0, time=tick - previous))
            previous = tick
        tr.append(mido.MetaMessage("end_of_track", time=0))
    mid.save(str(path))


_CHART = '''[Song]\n{\n  Resolution = 192\n  Offset = 0\n}\n[SyncTrack]\n{\n  0 = B 120000\n}\n[ExpertSingle]\n{\n  0 = N 0 24\n}\n[HardSingle]\n{\n  48 = N 1 24\n}\n[MediumSingle]\n{\n  96 = N 2 24\n}\n[EasySingle]\n{\n  144 = N 3 24\n}\n[ExpertDrums]\n{\n  192 = N 0 24\n}\n[HardDrums]\n{\n  240 = N 1 24\n}\n[MediumDrums]\n{\n  288 = N 2 24\n}\n[EasyDrums]\n{\n  336 = N 3 24\n}\n'''.encode()


def _sparse_chart():
    lines = []
    for i in range(24):
        lines.append(f"  {i * 48} = N {i % 4} 24")
    gems = "\n".join(lines)
    return ("[Song]\n{\n Resolution = 192\n Offset = 0\n}\n"
            "[SyncTrack]\n{\n 0 = B 120000\n}\n"
            f"[ExpertSingle]\n{{\n{gems}\n}}\n"
            f"[ExpertDrums]\n{{\n{gems}\n}}\n").encode()


def _package(path, chart=False):
    chart_bytes = _CHART if chart else None
    files = {"notes.chart": chart_bytes} if chart else {"notes.mid": _midi_bytes()}
    files["song.ogg"] = b"unchanged audio bytes"
    files["cover.png"] = b"unchanged artwork"
    path.write_bytes(sng.pack_sng([("name", "Unit Test"), ("artist", "Test")], files))


def test_midi_sng_generates_missing_difficulties_and_keeps_nested_assets(tmp_path):
    path = tmp_path / "sparse.sng"
    original_mid = _expert_only_midi_bytes()
    assets = {"notes.mid": original_mid, "song.ogg": b"audio",
              "nested/credits.txt": b"credit data", "unknown.bin": b"opaque"}
    path.write_bytes(sng.pack_sng([("name", "Sparse")], assets))

    result = sng.process_sng(str(path), ["Easy", "Medium", "Hard"],
                             do_expert_plus=False)
    assert result["status"] == "processed"
    output = sng.read_sng(str(path))
    assert output.files["song.ogg"] == b"audio"
    assert output.files["nested/credits.txt"] == b"credit data"
    assert output.files["unknown.bin"] == b"opaque"
    assert result["backup_path"]
    assert (tmp_path / "sparse.sng.bak.sng").exists() is False
    assert __import__("os").path.isfile(result["backup_path"])
    generated = mido.MidiFile(file=__import__("io").BytesIO(output.files["notes.mid"]))
    for part in ("PART GUITAR", "PART DRUMS"):
        tr = next(t for t in generated.tracks if (t.name or "").upper() == part)
        pitches = {m.note for m in tr if m.type == "note_on" and m.velocity}
        assert {60, 72, 84, 96} <= pitches


def test_midi_sng_keeps_authored_easy_notes_when_generating_other_tiers(tmp_path):
    path = tmp_path / "authored.sng"
    path.write_bytes(sng.pack_sng([("name", "Authored")], {
        "notes.mid": _midi_with_authored_easy(), "song.ogg": b"audio"}))
    result = sng.process_sng(str(path), ["Easy", "Medium", "Hard"],
                             do_expert_plus=False)
    assert result["status"] == "processed"
    output = sng.read_sng(str(path))
    mid = mido.MidiFile(file=__import__("io").BytesIO(output.files["notes.mid"]))
    for name in ("PART GUITAR", "PART DRUMS"):
        tr = next(t for t in mid.tracks if (t.name or "").upper() == name)
        t = 0
        authored_easy = []
        pitches = set()
        for msg in tr:
            t += msg.time
            if msg.type == "note_on" and msg.velocity:
                pitches.add(msg.note)
                if msg.note == 60 and t >= 9900:
                    authored_easy.append(t)
        assert authored_easy == [10000]
        assert {60, 72, 84, 96} <= pitches


def test_sng_preserves_phase_shift_sysex_octets_and_backup_restore(tmp_path):
    import io

    # Mido can write a valid 7-bit sysex. Replace one payload octet with the
    # Phase Shift 0xFF marker found in real charts, leaving the final 0x7F too.
    mid = mido.MidiFile(file=io.BytesIO(_expert_only_midi_bytes()))
    guitar = next(t for t in mid.tracks if (t.name or "").upper() == "PART GUITAR")
    guitar.insert(1, mido.Message("sysex", data=[0x50, 0x53, 0, 0, 0x7F, 0x7F]))
    authored = io.BytesIO()
    mid.save(file=authored)
    original_midi = authored.getvalue().replace(
        b"\xf0\x07\x50\x53\x00\x00\x7f\x7f\xf7",
        b"\xf0\x07\x50\x53\x00\x00\xff\x7f\xf7", 1)
    sysex_octets = b"\xf0\x07\x50\x53\x00\x00\xff\x7f\xf7"
    assert sysex_octets in original_midi

    path = tmp_path / "phase-shift.sng"
    path.write_bytes(sng.pack_sng([("name", "Phase Shift")], {
        "notes.mid": original_midi, "song.ogg": b"audio"}))
    result = sng.process_sng(str(path), ["Easy", "Medium", "Hard"],
                             do_expert_plus=False)
    assert result["status"] == "processed"
    assert sysex_octets in sng.read_sng(str(path)).files["notes.mid"]

    assert sng.restore_chart_sng(str(path), str(tmp_path))
    restored = sng.read_sng(str(path)).files["notes.mid"]
    assert restored == original_midi


@pytest.mark.parametrize("track_name", ["PART GUITAR", "TEXT EVENTS"])
def test_sng_rejects_invalid_channel_data_without_rewriting_package(tmp_path, track_name):
    # A high-bit byte where a channel data byte belongs is malformed MIDI.
    # Replacing it with 0x7F (mido clip=True) would silently rewrite authored data.
    name = track_name.encode("ascii")
    track = (b"\x00\xff\x03" + bytes([len(name)]) + name
             + b"\x00\x90\x3c\x64\x01\x90\x3d\xff\x00\xff\x2f\x00")
    raw_midi = (b"MThd\x00\x00\x00\x06\x00\x00\x00\x01\x01\xe0"
                + b"MTrk" + len(track).to_bytes(4, "big") + track)
    path = tmp_path / "bad-data.sng"
    path.write_bytes(sng.pack_sng([("name", "Bad MIDI")], {
        "notes.mid": raw_midi, "song.ogg": b"audio"}))
    before = path.read_bytes()

    with pytest.raises((ValueError, OSError)):
        sng.process_sng(str(path), ["Easy"], do_expert_plus=False)
    assert path.read_bytes() == before


def test_chart_sng_generates_tiers_in_place_and_keeps_chart_authorship(tmp_path):
    path = tmp_path / "chart-sparse.sng"
    source_chart = _sparse_chart()
    path.write_bytes(sng.pack_sng([("name", "Chart Source")], {
        "notes.chart": source_chart, "song.ogg": b"audio",
        "extras/info.txt": b"credits"}))
    result = sng.process_sng(str(path), ["Easy", "Medium", "Hard"],
                             do_expert_plus=False)
    assert result["status"] == "processed"
    pkg = sng.read_sng(str(path))
    assert "notes.mid" not in pkg.files
    assert pkg.files["song.ogg"] == b"audio"
    assert pkg.files["extras/info.txt"] == b"credits"
    chart_after = pkg.files["notes.chart"]
    # Original authored expert content is preserved verbatim within the updated
    # chart; generated sections are added for both instruments.
    assert b"[ExpertSingle]\n{\n  0 = N 0 24" in chart_after
    assert b"[ExpertDrums]\n{\n  0 = N 0 24" in chart_after
    for section in (b"[EasySingle]", b"[MediumSingle]", b"[HardSingle]",
                    b"[EasyDrums]", b"[MediumDrums]", b"[HardDrums]"):
        assert section in chart_after
    chart_file = tmp_path / "roundtrip.chart"
    chart_file.write_bytes(chart_after)
    from downcharter.chart import chart_to_midi
    restored = chart_to_midi(str(chart_file), all_difficulties=True)
    assert {"PART GUITAR", "PART DRUMS"} <= {
        (tr.name or "").upper() for tr in restored.tracks}
    assert {60, 72, 84, 96} <= {
        msg.note for tr in restored.tracks if (tr.name or "").upper() in
        {"PART GUITAR", "PART DRUMS"} for msg in tr
        if msg.type == "note_on" and msg.velocity}


def test_read_sng_preserves_metadata_and_decodes_chart_and_media(tmp_path):
    path = tmp_path / "chart.sng"
    _package(path, chart=True)
    pkg = sng.read_sng(str(path))
    assert pkg.metadata == [("name", "Unit Test"), ("artist", "Test")]
    assert pkg.files["notes.chart"] == _CHART
    assert pkg.files["song.ogg"] == b"unchanged audio bytes"


@pytest.mark.parametrize("chart", [False, True], ids=["midi", "chart"])
def test_process_sng_skips_populated_difficulties_without_repacking(tmp_path, monkeypatch, chart):
    path = tmp_path / ("chart.sng" if chart else "midi.sng")
    _package(path, chart=chart)
    original = path.read_bytes()
    monkeypatch.setattr(processor, "process_midi", lambda *a, **k: pytest.fail("must skip"))
    result = sng.process_sng(str(path), ["Easy", "Medium", "Hard"])
    assert result["status"] == "skipped"
    assert path.read_bytes() == original
    assert not (tmp_path / (path.name + ".bak.sng")).exists()


def test_process_sng_skips_without_selected_difficulties(tmp_path, monkeypatch):
    path = tmp_path / "skip.sng"
    _package(path)
    original = path.read_bytes()
    monkeypatch.setattr(processor, "process_midi", lambda *a, **k: pytest.fail("must skip"))
    assert sng.process_sng(str(path), []) == {"status": "skipped", "reason": "no difficulties selected"}
    assert path.read_bytes() == original
    assert not (tmp_path / "skip.sng.bak.sng").exists()


def test_process_sng_rejects_invalid_package_without_modifying_it(tmp_path):
    path = tmp_path / "broken.sng"
    path.write_bytes(b"not an SNG")
    original = path.read_bytes()
    with pytest.raises((ValueError, OSError)):
        sng.process_sng(str(path), ["Easy"])
    assert path.read_bytes() == original


def test_merge_generated_tiers_independently_per_instrument_and_rescales_ticks(tmp_path):
    source = tmp_path / "source.mid"
    reduced = tmp_path / "reduced.mid"
    merged = tmp_path / "merged.mid"
    # Guitar has authored Easy (including the open lane), while drums lacks it.
    _write_notes(source, 192, [
        ("PART GUITAR", [(100, 180, 59), (300, 360, 96)]),
        ("PART DRUMS", [(300, 360, 96)]),
        ("PART VOCALS", [(100, 180, 60)]),
    ])
    # Reducer output uses 480 TPB. Its Easy guitar event must be ignored, while
    # missing guitar tiers and all drum tiers are merged back at source timing.
    _write_notes(reduced, 480, [
        ("PART GUITAR", [(500, 560, 60), (600, 660, 72), (750, 810, 84)]),
        ("PART DRUMS", [(500, 560, 60), (600, 660, 72), (750, 810, 84)]),
    ])
    sng._merge_generated_difficulties(str(source), str(reduced),
                                      ["Easy", "Medium", "Hard"], str(merged))
    result = mido.MidiFile(str(merged))
    events = {}
    for tr in result.tracks:
        ticks = 0
        events[tr.name] = []
        for msg in tr:
            ticks += msg.time
            if msg.type == "note_on" and msg.velocity:
                events[tr.name].append((ticks, msg.note))
    # Easy authored note stays at 100; no duplicate reducer Easy appears at 200.
    assert (100, 59) in events["PART GUITAR"]
    assert (200, 60) not in events["PART GUITAR"]
    assert (240, 72) in events["PART GUITAR"]
    assert (300, 84) in events["PART GUITAR"]
    # Drum Easy was missing, so it is added too; all reducer ticks map 480→192.
    assert (200, 60) in events["PART DRUMS"]
    assert (240, 72) in events["PART DRUMS"]
    assert (300, 84) in events["PART DRUMS"]
    assert events["PART VOCALS"] == [(100, 60)]


def test_titlecase_difficulty_and_open_only_tier_count_as_authored():
    events = [AbsEvent(10, mido.Message("note_on", note=59, velocity=100, time=0))]
    assert processor._diff_already_charted(events, "Easy")
    assert not processor._diff_already_charted(events, "Medium")


def test_vocals_only_sng_skips_as_no_instrument_difficulty_is_generatable(tmp_path, monkeypatch):
    path = tmp_path / "vocals.sng"
    _write_notes(tmp_path / "vocals.mid", 480,
                 [("PART VOCALS", [(0, 120, 60), (240, 360, 62)])])
    path.write_bytes(sng.pack_sng([("name", "Vocal-only")], {
        "notes.mid": (tmp_path / "vocals.mid").read_bytes(), "song.ogg": b"audio"}))
    original = path.read_bytes()
    monkeypatch.setattr(processor, "process_midi", lambda *a, **k: pytest.fail("must skip"))
    result = sng.process_sng(str(path), ["Easy", "Medium", "Hard"])
    assert result["status"] == "skipped"
    assert path.read_bytes() == original


def test_candidate_corruption_is_rejected_before_replace_or_backup(tmp_path, monkeypatch):
    path = tmp_path / "candidate-corrupt.sng"
    path.write_bytes(sng.pack_sng([("name", "Sparse")], {
        "notes.mid": _expert_only_midi_bytes(), "song.ogg": b"audio"}))
    original = path.read_bytes()

    def fake_processor(src, dst, *args, **kwargs):
        shutil.copyfile(src, dst)
        return {}

    def corrupt_candidate(metadata, files, out_path, xor_mask, cancel=None):
        with open(out_path, "wb") as f:
            f.write(b"bad candidate")

    monkeypatch.setattr(processor, "process_midi", fake_processor)
    monkeypatch.setattr(sng, "_pack_sng_paths", corrupt_candidate)
    with pytest.raises(ValueError, match="SNG|Sng|section|identifier|magic"):
        sng.process_sng(str(path), ["Easy"])
    assert path.read_bytes() == original
    assert not list(tmp_path.glob("*.chartbak"))


def test_process_sng_cancellation_before_work_is_non_destructive(tmp_path, monkeypatch):
    path = tmp_path / "cancel.sng"
    _package(path)
    original = path.read_bytes()
    cancel = threading.Event()
    cancel.set()
    monkeypatch.setattr(processor, "process_midi", lambda *a, **k: pytest.fail("must cancel"))
    assert sng.process_sng(str(path), ["Easy"], cancel=cancel) == {"status": "cancelled"}
    assert path.read_bytes() == original
    assert not list(tmp_path.glob("*.chartbak"))


def test_process_sng_cancellation_after_processing_does_not_commit(tmp_path, monkeypatch):
    path = tmp_path / "late-cancel.sng"
    path.write_bytes(sng.pack_sng([("name", "Sparse")], {
        "notes.mid": _expert_only_midi_bytes(), "song.ogg": b"audio"}))
    original = path.read_bytes()
    cancel = threading.Event()

    def process(src, dst, *args, **kwargs):
        shutil.copyfile(src, dst)
        cancel.set()
        return {}

    monkeypatch.setattr(processor, "process_midi", process)
    assert sng.process_sng(str(path), ["Easy"], cancel=cancel) == {"status": "cancelled"}
    assert path.read_bytes() == original
    assert not list(tmp_path.glob("*.chartbak"))
