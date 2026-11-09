import random
import subprocess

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
    ck.save({"i": 0})

    def cut_short(obj, f):
        open(f, "wb").write(b"half a checkpoint")
        raise Preempted

    monkeypatch.setattr(C.torch, "save", cut_short)
    with pytest.raises(Preempted):
        ck.save({"i": 1})
    assert [p.name for p in ck.files()] == ["ckpt-000000.pt"]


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


def test_gsutil_copy_copies_the_new_file_and_removes_the_dropped_ones(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(C.subprocess, "run", lambda argv: calls.append(argv) or subprocess.CompletedProcess(argv, 0))
    ck = C.Checkpoints(tmp_path, mirror=C.gsutil_copy("gs://bucket/run"))
    for i in range(3):
        ck.save({"i": i})
    assert calls == [
        ["gsutil", "-q", "cp", str(tmp_path / "ckpt-000000.pt"), "gs://bucket/run/ckpt-000000.pt"],
        ["gsutil", "-q", "cp", str(tmp_path / "ckpt-000001.pt"), "gs://bucket/run/ckpt-000001.pt"],
        ["gsutil", "-q", "cp", str(tmp_path / "ckpt-000002.pt"), "gs://bucket/run/ckpt-000002.pt"],
        ["gsutil", "-q", "rm", "gs://bucket/run/ckpt-000000.pt"],
    ]
