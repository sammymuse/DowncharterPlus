"""Integration coverage for native SNG processing in the folder workflow."""
from downcharter import processor, sng


def _quiet_log(*_args, **_kwargs):
    pass


def test_find_sngs_recurses_and_excludes_backups(tmp_path):
    nested = tmp_path / "album" / "song"
    nested.mkdir(parents=True)
    first = tmp_path / "top.SNG"
    second = nested / "song.sng"
    backup = nested / "song.chartbak"
    for path in (first, second, backup):
        path.write_bytes(b"pkg")

    assert processor.find_sngs(str(tmp_path)) == sorted(
        [str(first), str(second)])


def test_process_folder_combines_midi_and_sng_progress_and_backup_choice(
        tmp_path, monkeypatch):
    midi = tmp_path / "track.mid"
    midi.write_bytes(b"midi")
    package = tmp_path / "nested" / "track.sng"
    package.parent.mkdir()
    package.write_bytes(b"package")

    def fake_midi(*_args, **_kwargs):
        return {"converted_2x": 0, "total_kicks": 0,
                "diffs_skipped": [], "venue_skipped": False}

    observed = {}

    def fake_sng(path, diffs, **kwargs):
        observed.update(path=path, diffs=diffs, backup=kwargs["backup"],
                        backup_dir=kwargs["backup_dir"])
        return {"status": "processed"}

    monkeypatch.setattr(processor, "process_midi", fake_midi)
    monkeypatch.setattr(sng, "process_sng", fake_sng)
    statuses = []
    completed = []
    processor.process_folder(
        str(tmp_path), ["hard"], False, 125, _quiet_log,
        status_fn=statuses.append,
        done_fn=lambda ok, errors, total: completed.append((ok, errors, total)),
        backup_sng=False,
        sng_backup_dir=str(tmp_path / "originals"),
    )

    assert statuses == ["1/2  track.mid", "2/2  nested/track.sng"]
    assert completed == [(2, 0, 2)]
    assert observed == {"path": str(package), "diffs": ["hard"], "backup": False,
                        "backup_dir": str(tmp_path / "originals")}


def test_revert_folder_restores_chart_without_replacing_other_assets(tmp_path):
    original = tmp_path / "My Song.SNG"
    backup_dir = tmp_path / "originals"
    chart_before = b"original chart"
    original.write_bytes(sng.pack_sng([("name", "song")], {
        "notes.chart": chart_before, "song.ogg": b"audio", "cover.png": b"art"}))
    sng.backup_chart_sng(str(original), backup_dir=str(backup_dir))
    original.write_bytes(sng.pack_sng([("name", "song")], {
        "notes.chart": b"processed chart", "song.ogg": b"audio", "cover.png": b"art"}))

    reverted = []
    processor.revert_folder(
        str(tmp_path), _quiet_log, sng_backup_dir=str(backup_dir),
        done_fn=reverted.append,
    )

    assert reverted == [1]
    restored = sng.read_sng(str(original))
    assert restored.files["notes.chart"] == chart_before
    assert restored.files["song.ogg"] == b"audio"
    assert restored.files["cover.png"] == b"art"

