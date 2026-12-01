"""Chart-only SNG backup and restore coverage."""

import os
import threading
import zipfile

import pytest

from downcharter import processor, sng


def _chart_package(path, *, chart_name="notes.chart", media=b"audio-v1",
                   metadata="before"):
    chart = b"[Song]\n{\n Resolution = 192\n}\n[ExpertSingle]\n{\n 0 = N 0 24\n}\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(sng.pack_sng(
        [("name", metadata), ("artist", "Test")],
        {chart_name: chart, "song.ogg": media, "cover.png": b"cover-v1",
         "extras/readme.txt": b"keep me"},
    ))
    return chart


def _edited_package(path, chart_name="notes.chart"):
    pkg = sng.read_sng(str(path))
    files = dict(pkg.files)
    files[chart_name] = b"[Song]\n{\n Resolution = 192\n}\n[ExpertSingle]\n{\n 0 = N 1 36\n}\n"
    files["song.ogg"] = b"audio-current"
    files["cover.png"] = b"cover-current"
    path.write_bytes(sng.pack_sng([("name", "after"), ("artist", "Test")], files))


@pytest.mark.parametrize("chart_name", ["notes.chart", "notes.mid"])
def test_chart_only_backup_restores_chart_and_keeps_current_nonchart_data(tmp_path, chart_name):
    source = tmp_path / "song.sng"
    backup_dir = tmp_path / "originals"
    original_chart = _chart_package(source, chart_name=chart_name)

    sidecar = sng.backup_chart_sng(str(source), backup_dir=str(backup_dir))
    assert sidecar
    assert os.path.isfile(sidecar)
    assert not (tmp_path / "song.sng.bak.sng").exists()

    _edited_package(source, chart_name)
    assert sng.restore_chart_sng(str(source), backup_dir=str(backup_dir))
    restored = sng.read_sng(str(source))
    assert restored.files[chart_name] == original_chart
    assert restored.files["song.ogg"] == b"audio-current"
    assert restored.files["cover.png"] == b"cover-current"
    assert restored.files["extras/readme.txt"] == b"keep me"
    assert dict(restored.metadata)["name"] == "after"


def test_chart_backup_names_are_collision_safe_and_first_backup_is_preserved(tmp_path):
    backup_dir = tmp_path / "backups"
    a = tmp_path / "a" / "same.sng"
    b = tmp_path / "b" / "same.sng"
    original_a = _chart_package(a, metadata="A")
    original_b = _chart_package(b, metadata="B")

    backup_a = sng.backup_chart_sng(str(a), backup_dir=str(backup_dir))
    backup_b = sng.backup_chart_sng(str(b), backup_dir=str(backup_dir))
    assert backup_a != backup_b
    _edited_package(a)
    assert sng.backup_chart_sng(str(a), backup_dir=str(backup_dir)) == backup_a
    assert sng.restore_chart_sng(str(a), backup_dir=str(backup_dir))
    assert sng.restore_chart_sng(str(b), backup_dir=str(backup_dir))
    assert sng.read_sng(str(a)).files["notes.chart"] == original_a
    assert sng.read_sng(str(b)).files["notes.chart"] == original_b


def test_chart_backup_skips_packages_without_chart(tmp_path):
    path = tmp_path / "midi.sng"
    path.write_bytes(sng.pack_sng([("name", "MIDI")], {
        "song.ogg": b"audio", "cover.png": b"cover"}))
    assert sng.backup_chart_sng(str(path), backup_dir=str(tmp_path / "backups")) is None
    assert sng.restore_chart_sng(str(path), backup_dir=str(tmp_path / "backups")) is False
    assert not (tmp_path / "backups").exists()


def test_chart_backup_cancellation_and_corrupt_backup_do_not_modify_source(tmp_path):
    path = tmp_path / "song.sng"
    _chart_package(path)
    cancelled = threading.Event()
    cancelled.set()
    with pytest.raises(InterruptedError):
        sng.backup_chart_sng(str(path), backup_dir=str(tmp_path / "backups"), cancel=cancelled)
    assert not (tmp_path / "backups").exists()

    sidecar = sng.backup_chart_sng(str(path), backup_dir=str(tmp_path / "backups"))
    backup_path = sidecar
    with zipfile.ZipFile(backup_path, "r") as zf:
        manifest = zf.read("manifest.json")
        chart = zf.read("chart.bin")
    with zipfile.ZipFile(backup_path, "w") as zf:
        zf.writestr("manifest.json", manifest)
        zf.writestr("chart.bin", chart[:-1] + bytes([chart[-1] ^ 1]))
    _edited_package(path)
    edited = path.read_bytes()
    with pytest.raises((ValueError, OSError)):
        sng.restore_chart_sng(str(path), backup_dir=str(tmp_path / "backups"))
    assert path.read_bytes() == edited


def test_revert_folder_restores_chart_backup_from_configured_folder(tmp_path):
    chart = tmp_path / "chart.sng"
    original_chart = _chart_package(chart)
    backup_dir = tmp_path / "central-backups"
    sng.backup_chart_sng(str(chart), backup_dir=str(backup_dir))
    _edited_package(chart)

    processor.revert_folder(str(tmp_path), lambda *_: None,
                            sng_backup_dir=str(backup_dir))
    restored_chart = sng.read_sng(str(chart))
    assert restored_chart.files["notes.chart"] == original_chart
    assert restored_chart.files["song.ogg"] == b"audio-current"
