"""Integration coverage for native SNG processing in the folder workflow."""
from downcharter import processor, sng


def _quiet_log(*_args, **_kwargs):
    pass


def test_find_sngs_recurses_and_excludes_backups(tmp_path):
    nested = tmp_path / "album" / "song"
    nested.mkdir(parents=True)
    first = tmp_path / "top.SNG"
    second = nested / "song.sng"
    backup = nested / "song.bak.sng"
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
        observed.update(path=path, diffs=diffs, backup=kwargs["backup"])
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
    )

    assert statuses == ["1/2  track.mid", "2/2  nested/track.sng"]
    assert completed == [(2, 0, 2)]
    assert observed == {"path": str(package), "diffs": ["hard"], "backup": False}


def test_revert_folder_restores_uppercase_sng_filename(tmp_path):
    original = tmp_path / "My Song.SNG"
    backup = tmp_path / "My Song.SNG.bak.sng"
    original.write_bytes(b"processed package")
    backup.write_bytes(sng.pack_sng([], {"asset.txt": b"original package"}))

    reverted = []
    processor.revert_folder(
        str(tmp_path), _quiet_log,
        done_fn=reverted.append,
    )

    assert reverted == [1]
    assert original.read_bytes() == backup.read_bytes()

