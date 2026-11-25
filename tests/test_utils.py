import pytest

from wrf_ensembly import utils
from wrf_ensembly.utils import int_to_letter_numeral


def test_int_to_letter_numeral():
    # Test case 1: i = 1
    assert int_to_letter_numeral(1) == "AAA"

    # Test case 2: i = 26
    assert int_to_letter_numeral(26) == "AAZ"

    # Test case 3: i = 27
    assert int_to_letter_numeral(27) == "ABA"

    # Test case 4: i = 28
    assert int_to_letter_numeral(28) == "ABB"

    # Test case 4: i = 53
    assert int_to_letter_numeral(53) == "ACA"

    # Test case 5: i = 676
    assert int_to_letter_numeral(676) == "AZZ"

    # Test case 6: i = 677
    assert int_to_letter_numeral(677) == "BAA"

    # Test case 7: i = 17576
    assert int_to_letter_numeral(17576) == "ZZZ"

    # Test case 8: i = 17577
    with pytest.raises(ValueError):
        int_to_letter_numeral(17577)


@pytest.mark.parametrize(
    "value, seconds",
    [
        ("30", 30 * 60),
        ("30:15", 30 * 60 + 15),
        ("12:00:00", 12 * 3600),
        ("01:02:03", 3723),
        ("1-0", 24 * 3600),
        ("2-03", 51 * 3600),
        ("1-02:30", 26 * 3600 + 30 * 60),
        ("1-02:30:05", 26 * 3600 + 30 * 60 + 5),
    ],
)
def test_parse_slurm_time(value, seconds):
    assert utils.parse_slurm_time(value) == seconds


@pytest.mark.parametrize("value", ["", "12h", "1-", "1:2:3:4", "-5"])
def test_parse_slurm_time_rejects_garbage(value):
    with pytest.raises(ValueError):
        utils.parse_slurm_time(value)


def test_format_slurm_time_rounds_up_and_parses_back():
    assert utils.format_slurm_time(3600) == "0-01:00:00"
    assert utils.format_slurm_time(3601) == "0-01:01:00"
    assert utils.format_slurm_time(26.5 * 3600) == "1-02:30:00"
    assert utils.parse_slurm_time(utils.format_slurm_time(7322)) == 7380


def test_copy_replace_readonly_and_symlink_destination(tmp_path):
    source = tmp_path / "original.dat"
    source.write_bytes(b"coefficient data")
    source.chmod(0o444)
    target = tmp_path / "work" / "cloud.dat"
    for _ in range(2):
        utils.copy_replace(source, target)
        assert target.read_bytes() == source.read_bytes()
        assert target.stat().st_mode & 0o777 == 0o444
    target.unlink()
    target.symlink_to(source)
    utils.copy_replace(source, target)
    assert not target.is_symlink()
    assert source.read_bytes() == b"coefficient data"
    assert source.stat().st_mode & 0o777 == 0o444
    assert not list(target.parent.glob(".copy-*"))


def test_copy_replace_failure_keeps_previous_file(tmp_path, monkeypatch):
    source = tmp_path / "source"
    source.write_text("new")
    target = tmp_path / "target"
    target.write_text("old")
    target.chmod(0o444)

    def failed_copy(src, dest):
        dest.write_text("partial")
        raise OSError("copy interrupted")

    monkeypatch.setattr(utils.shutil, "copy", failed_copy)
    with pytest.raises(OSError, match="interrupted"):
        utils.copy_replace(source, target)
    assert target.read_text() == "old"
    assert not list(tmp_path.glob(".copy-*"))


def test_copy_replace_identical_path_rejected(tmp_path):
    source = tmp_path / "source"
    source.write_text("keep")
    with pytest.raises(utils.shutil.SameFileError):
        utils.copy_replace(source, source)
    assert source.read_text() == "keep"


def test_dart_setup_repeats_with_readonly_extra_file(tmp_path):
    from copy import deepcopy
    from types import SimpleNamespace
    from wrf_ensembly.experiment import Experiment

    source = tmp_path / "coeff.dat"
    source.write_bytes(b"read-only coefficients")
    source.chmod(0o444)
    exp = object.__new__(Experiment)
    exp.paths = SimpleNamespace(dart_work_dir=tmp_path / "dart")
    exp.state_machine = SimpleNamespace(current_cycle_idx=0)
    exp.cfg = SimpleNamespace(
        dart_namelist={"filter_nml": {}, "model_nml": {}, "obs_kind_nml": {}},
        assimilation=SimpleNamespace(n_members=20),
        extra_dart_files=[SimpleNamespace(source=source, destination_name="cloud.dat")],
    )
    exp.inflation = SimpleNamespace(prepare_cycle=lambda nml, cycle: deepcopy(nml))
    exp.setup_dart()
    exp.setup_dart()
    assert (exp.paths.dart_work_dir / "cloud.dat").read_bytes() == source.read_bytes()
    assert source.stat().st_mode & 0o777 == 0o444
