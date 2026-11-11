import random

import numpy as np
import pytest
import torch

from ml4fg import checkpoint as C


def test_each_save_is_a_new_file_and_the_previous_one_is_kept(tmp_path):
    mirrored = []
    ck = C.Checkpoints(tmp_path, mirror=lambda path, dropped: mirrored.append((path.name, [p.name for p in dropped])))
    assert ck.latest() is None
    for i in range(3):
        ck.save({"i": i})
    assert sorted(p.name for p in tmp_path.iterdir()) == ["ckpt-000001.pt", "ckpt-000002.pt"]
    assert mirrored == [("ckpt-000000.pt", []), ("ckpt-000001.pt", []), ("ckpt-000002.pt", ["ckpt-000000.pt"])]
    assert ck.latest() == {"i": 2}


def test_latest_is_the_newest_file_that_loads(tmp_path):
    ck = C.Checkpoints(tmp_path)
    for i in range(2):
        ck.save({"i": i})
    (tmp_path / "ckpt-000001.pt").write_bytes(b"cut short by a preemption")
    (tmp_path / "ckpt-000009.tmp").write_bytes(b"an unfinished save")
    assert ck.latest() == {"i": 0}


class Preempted(Exception):
    pass


def test_a_save_cut_short_leaves_no_file_under_a_checkpoint_name(tmp_path, monkeypatch):
    ck = C.Checkpoints(tmp_path)
    for i in range(2):
        ck.save({"i": i})

    def cut_short(obj, f):
        open(f, "wb").write(b"half a checkpoint")
        raise Preempted

    monkeypatch.setattr(C.torch, "save", cut_short)
    with pytest.raises(Preempted):
        ck.save({"i": 2})
    assert [p.name for p in ck.files()] == ["ckpt-000000.pt", "ckpt-000001.pt"] and ck.latest() == {"i": 1}


def test_a_save_fsyncs_the_whole_file_before_the_rename_and_the_directory_after_it(tmp_path, monkeypatch):
    events, fsync, replace = [], C.fsync, C.os.replace

    def synced(path):
        events.append(("fsync", path.name, torch.load(path) if path.is_file() else None))
        fsync(path)

    def renamed(src, dst):
        events.append(("replace", src.name, dst.name))
        replace(src, dst)

    monkeypatch.setattr(C, "fsync", synced)
    monkeypatch.setattr(C.os, "replace", renamed)
    C.Checkpoints(tmp_path / "ckpt").save({"i": 7})
    assert events == [("fsync", "ckpt-000000.tmp", {"i": 7}), ("replace", "ckpt-000000.tmp", "ckpt-000000.pt"), ("fsync", "ckpt", None)]


def test_files_are_ordered_by_number_not_by_name(tmp_path):
    for n in (999999, 1000000):
        torch.save({"n": n}, tmp_path / f"ckpt-{n:06d}.pt")
    assert C.Checkpoints(tmp_path).latest() == {"n": 1000000}


def test_rng_states_survive_a_checkpoint(tmp_path):
    ck = C.Checkpoints(tmp_path)
    ck.save({"rng": C.rng_state()})
    draws = random.random(), np.random.rand(), torch.rand(()).item()
    C.set_rng_state(ck.latest()["rng"])
    assert (random.random(), np.random.rand(), torch.rand(()).item()) == draws


@pytest.fixture
def fake_gsutil(tmp_path, monkeypatch):
    """A gsutil on PATH that logs its arguments and fails `cp` when CP_FAILS is set, or sleeps CP_SLEEP seconds."""
    bin_dir, log = tmp_path / "bin", tmp_path / "gsutil.log"
    bin_dir.mkdir()
    (bin_dir / "gsutil").write_text('#!/bin/sh\necho "$@" >> "$GSUTIL_LOG"\n[ "$2" = cp ] || exit 0\n'
                                    'sleep "${CP_SLEEP:-0}"\n[ -z "$CP_FAILS" ]\n')
    (bin_dir / "gsutil").chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}:/bin:/usr/bin")
    monkeypatch.setenv("GSUTIL_LOG", str(log))
    return lambda: log.read_text().splitlines() if log.exists() else []


def saved_three(tmp_path):
    ck = C.Checkpoints(tmp_path / "ckpt", mirror=C.gsutil_copy("gs://bucket/run"))
    for i in range(3):
        ck.save({"i": i})
    return f"-q cp {tmp_path / 'ckpt'}/ckpt-00000"


def test_gsutil_copy_copies_each_new_file_and_then_removes_the_dropped_one(tmp_path, fake_gsutil):
    cp = saved_three(tmp_path)
    assert fake_gsutil() == [f"{cp}0.pt gs://bucket/run/ckpt-000000.pt", f"{cp}1.pt gs://bucket/run/ckpt-000001.pt",
                             f"{cp}2.pt gs://bucket/run/ckpt-000002.pt", "-q rm gs://bucket/run/ckpt-000000.pt"]


def test_a_failed_copy_removes_nothing_from_the_bucket(tmp_path, fake_gsutil, monkeypatch):
    monkeypatch.setenv("CP_FAILS", "1")
    saved_three(tmp_path)
    assert [line.split()[1] for line in fake_gsutil()] == ["cp", "cp", "cp"]


def test_a_copy_over_the_timeout_counts_as_failed(tmp_path, fake_gsutil, monkeypatch, capsys):
    monkeypatch.setenv("CP_SLEEP", "5")
    monkeypatch.setattr(C, "GSUTIL_SECONDS", 0.5)
    saved_three(tmp_path)
    assert capsys.readouterr().err.count("gsutil cp failed: TimeoutExpired") == 3
    assert not [line for line in fake_gsutil() if line.split()[1] == "rm"]


def test_a_missing_gsutil_is_reported_and_training_goes_on(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("PATH", str(tmp_path))
    ck = C.Checkpoints(tmp_path / "ckpt", mirror=C.gsutil_copy("gs://bucket/run"))
    ck.save({"i": 0})
    assert ck.latest() == {"i": 0} and "gsutil cp failed" in capsys.readouterr().err
