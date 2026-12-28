import os
from pathlib import Path

import geometry as g
import numpy as np
import pytest
from pytest import approx

from flightdata import Origin
from flightdata.scripts import collect_logs as cl
from flightdata.scripts import flightline as fl

LOGS = "test/data/script_tests"


def test_get_bin_from_number():
    assert fl.get_bin_from_number(Path(LOGS), 1).stem == "c6_on_0001"
    assert fl.get_bin_from_number(Path(LOGS), "3").stem == "center_0003"


def test_get_bin_from_number_is_exact(tmp_path):
    for name in ["00000011.BIN", "00000001.BIN", "00000021.bin"]:
        (tmp_path / name).write_bytes(b"x")
    assert fl.get_bin_from_number(tmp_path, "1").name == "00000001.BIN"
    with pytest.raises(FileNotFoundError):
        fl.get_bin_from_number(tmp_path, "2")


def test_flightline_two_bins():
    box, name = fl.create_flightline(fl.parse_args(["-l", LOGS, "-p", "pilot_0004.BIN", "-c", "3"]))
    assert name == "pilot_0004"
    assert isinstance(box.pos, g.GPS)


def test_flightline_c6on():
    box, name = fl.create_flightline(fl.parse_args(["-l", LOGS, "-p", "1"]))
    assert name == "c6_on_0001"
    assert np.degrees(box.heading) == approx(-34.44699010)


def test_flightline_direction_is_in_degrees(tmp_path):
    box, _ = fl.create_flightline(fl.parse_args(["-l", LOGS, "-p", "1", "-d", "90"]))
    out = tmp_path / "box.f3a"
    box.to_f3a_zone(out)
    assert np.degrees(Origin.from_f3a_zone(out).heading) == approx(90, abs=0.1)


def test_flightline_switch_not_used():
    with pytest.raises(ValueError, match="switched on"):
        fl.create_flightline(fl.parse_args(["-l", LOGS, "-p", "1", "-i", "12"]))


def make_log(path: Path, content: bytes, mtime=1.7e9):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    os.utime(path, (mtime, mtime))
    return path


def files(folder: Path):
    return {p.name: p.read_bytes() for p in folder.rglob("*") if p.is_file()}


def test_collect_never_overwrites_or_touches_the_card(tmp_path):
    card, dest = tmp_path / "card", tmp_path / "dest"
    make_log(card / "APM/LOGS/00000001.BIN", b"first flight")
    cl.collect(card, dest)
    # the card is wiped and the numbering starts again on the same day
    make_log(card / "APM/LOGS/00000001.BIN", b"second flight")
    cl.collect(card, dest)

    assert files(dest) == {"00000001.BIN": b"first flight", "00000001_2.BIN": b"second flight"}
    assert files(card) == {"00000001.BIN": b"second flight"}


def test_collect_skips_logs_already_saved(tmp_path):
    card, dest = tmp_path / "card", tmp_path / "dest"
    make_log(card / "00000001.bin", b"flight")
    (copied, _, _) = cl.collect(card, dest)
    copied[0].rename(copied[0].with_name("warm_up_0001.BIN"))
    assert cl.collect(card, dest)[0] == []


def test_collect_without_a_clock_or_contents(tmp_path):
    card, dest = tmp_path / "card", tmp_path / "dest"
    make_log(card / "00000001.BIN", b"flight", mtime=315532800)
    make_log(card / "00000002.BIN", b"")
    copied, skipped, failed = cl.collect(card, dest)
    assert copied == [dest / "no_date/00000001.BIN"]
    assert len(skipped) == 1 and failed == []


def test_collect_dry_run_writes_nothing(tmp_path):
    card, dest = tmp_path / "card", tmp_path / "dest"
    make_log(card / "00000001.BIN", b"flight")
    assert len(cl.collect(card, dest, dry_run=True)[0]) == 1
    assert not dest.exists()


@pytest.mark.parametrize("where", [0, 0.5, 1])
def test_collect_tells_large_logs_apart(tmp_path, monkeypatch, where):
    monkeypatch.setattr(cl, "SAMPLE", 4)
    old = bytearray(b"a" * 100)
    new = old.copy()
    new[int(where * 99)] = ord("b")
    a = make_log(tmp_path / "a.BIN", bytes(old))
    b = make_log(tmp_path / "b.BIN", bytes(new))
    assert not cl.same_log(a, b)
    assert cl.same_log(a, a)


def test_collect_full_check_reads_everything(tmp_path, monkeypatch):
    monkeypatch.setattr(cl, "SAMPLE", 4)
    a = make_log(tmp_path / "a.BIN", b"a" * 100)
    b = make_log(tmp_path / "b.BIN", b"a" * 20 + b"b" + b"a" * 79)
    assert cl.same_log(a, b)
    assert not cl.same_log(a, b, full=True)
