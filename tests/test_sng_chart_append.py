import mido

from downcharter.chart import chart_to_midi
from downcharter.sng import _append_chart_difficulties


def _processed_midi(path):
    mid = mido.MidiFile(ticks_per_beat=480)
    track = mido.MidiTrack()
    track.name = "PART GUITAR"
    track.extend([
        mido.Message("note_on", note=60, velocity=100, time=10),
        mido.Message("note_off", note=60, velocity=0, time=20),
        mido.MetaMessage("end_of_track", time=0),
    ])
    mid.tracks.append(track)
    mid.save(path)


def test_generated_gems_insert_into_marker_only_chart_section(tmp_path):
    chart = tmp_path / "notes.chart"
    output = tmp_path / "updated.chart"
    midi = tmp_path / "processed.mid"
    original = (b"[Song]\n{\n  Resolution = 192\n}\n"
                b"[EasySingle]\n{\n  10 = N 5 0\n}\n")
    chart.write_bytes(original)
    _processed_midi(midi)

    _append_chart_difficulties(str(chart), str(midi), ["easy"], str(output))

    result = output.read_bytes()
    assert result.count(b"[EasySingle]") == 1
    assert b"10 = N 5 0\n" in result
    assert b"4 = N 0 8\n" in result
    converted = chart_to_midi(str(output), all_difficulties=True, apply_offset=False)
    easy = next(track for track in converted.tracks if track.name == "PART GUITAR")
    assert any(msg.type == "note_on" and msg.note == 60 and msg.velocity > 0 for msg in easy)


def test_generated_gems_insert_into_empty_chart_section(tmp_path):
    chart = tmp_path / "notes.chart"
    output = tmp_path / "updated.chart"
    midi = tmp_path / "processed.mid"
    chart.write_bytes(b"[Song]\n{\n Resolution = 192\n}\n[EasySingle]\n{\n}\n")
    _processed_midi(midi)

    _append_chart_difficulties(str(chart), str(midi), ["easy"], str(output))

    result = output.read_bytes()
    assert result.count(b"[EasySingle]") == 1
    assert b"[EasySingle]\n{\n  4 = N 0 8\n}\n" in result
