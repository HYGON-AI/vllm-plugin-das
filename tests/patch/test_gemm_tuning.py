# SPDX-License-Identifier: Apache-2.0
"""CPU tests for decision order, MLS encoding and launch lifetime."""

import gc
import multiprocessing
import os
import sys
from array import array
from dataclasses import replace
from pathlib import Path

import pytest

from vllm_hcu.gemm_tuning import launcher, tables
from vllm_hcu.gemm_tuning.policy import BUILTIN, TARGET, Profile, Shape

A = "Cijk_Ailk_Bjlk_BBH_A"
B = "Cijk_Ailk_Bjlk_BBH_B"
C = "Cijk_Alik_Bljk_BBH_C"
NT = Shape("bf16", "NT", 8, 16, 32)
TN = Shape("bf16", "TN", 16, 8, 32)
BAND = {"first": 4, "last": 16, "step": 2, "verified": True}


def entry(shape=NT, kernel=A, **extra):
    return {**vars(shape), "kernel": kernel, "verified": True, **extra}


def profile(*items):
    return Profile({"target": TARGET, "entries": list(items)})


def test_priorities_and_bounded_nearest():
    p = profile(entry(segment=BAND), entry(NT.at(12), B, segment=BAND))
    assert p.select(NT, True).priority == "P1"
    assert p.select(NT.at(6), True).priority == "P2"
    assert p.select(NT.at(6), False).priority == "P3"
    assert p.select(NT.at(10), False).kernel == A
    assert p.select(NT.at(14), False).kernel == B
    for shape in (
        NT.at(3),
        NT.at(7),
        NT.at(18),
        TN,
        replace(NT, k=16),
        replace(NT, b=2),
        replace(NT, dtype="f8ss"),
        replace(NT, n=32),
    ):
        assert p.select(shape, False).priority == "P4"
    assert p.select(NT.at(18), True).priority == "P2"


def test_unverified_and_invalid():
    assert not profile(entry(verified=False)).exact
    assert not profile(entry(segment=dict(BAND, verified=False))).near
    with pytest.raises(ValueError, match="Conflicting"):
        profile(entry(), entry(kernel=B))
    with pytest.raises(ValueError, match="target"):
        Profile({"target": "another-build", "entries": []})
    for bad in [
        entry(kernel=C),
        entry(segment=dict(BAND, step=0)),
        entry(m=True),
        entry(layout="TT"),
        entry(segment=dict(BAND, first=5)),
        entry(kernel=A + "\n"),
    ]:
        with pytest.raises(ValueError):
            profile(bad)


def write_words(path, data):
    path.write_bytes(array("i", data).tobytes())


@pytest.fixture
def stock(tmp_path, monkeypatch):
    root = tmp_path / "stock"
    root.mkdir()
    # NT custom has two single batch entries and a separate multi-batch record.
    dat = []
    grid = []
    ai = []
    for i in range(66):
        if i == 19:
            dat.extend([2, 0, 6, 8, 16, 16, 32, 32, 1, 1, 0, 0, 1, 2, 8, 16, 32, 2, 1])
            grid.extend([4, 0, 2, 1, 1, 14, 16, 32, 1, 0, 0, 0, 0, -1, 1])
        else:
            dat.extend([-1, 0, -1, 0])
            grid.extend([-1, 0, -1, 0])
    for i in range(10):
        ai.extend([2, 1, 1, 2, 16, 32, 6, 8, 0, 0] if i == 3 else [-1, 0])
    write_words(root / tables.CUSTOM[0], dat)
    (root / tables.CUSTOM[1]).write_text("old\nbatched\n")
    write_words(root / tables.GRID, grid)
    write_words(root / tables.INFER[0], ai)
    (root / tables.INFER[1]).write_text("infer\n")
    (root / "code.hsaco").write_bytes(b"unchanged")
    monkeypatch.setattr(launcher, "ROOT", root)
    monkeypatch.delenv(launcher.LIBPATH, raising=False)
    monkeypatch.delenv(launcher.PROFILE, raising=False)
    return root


def test_compiled_priority_and_preservation(stock, tmp_path):
    orig = {f.name: f.read_bytes() for f in stock.iterdir()}
    p = profile(entry(segment=BAND), entry(TN, C, segment=BAND))
    dest = tmp_path / "private"
    dest.mkdir()
    choices = tables.compile_profile(stock, dest, p)
    assert choices[NT.at(6)].priority == "P2"  # custom
    assert choices[NT.at(14)].priority == "P2"  # general grid
    assert choices[TN.at(6)].priority == "P2"  # inference
    assert choices[TN].priority == "P1"
    assert choices[TN.at(10)].priority == "P3"
    words = array("i", (dest / tables.CUSTOM[0]).read_bytes())
    names = (dest / tables.CUSTOM[1]).read_text().splitlines()
    start = 19 * 4
    # M=4,6,8,10,12,14,16. Both 14 and 16 are exact grid coordinates.
    assert list(words[start + 2 : start + 7]) == [4, 6, 8, 10, 12]
    assert words[start] == 5
    ids = words[start + 22 : start + 27]
    assert [names[i] for i in ids] == [A, "old", A, A, A]
    assert names[words[start + 33]] == "batched"
    assert (dest / "code.hsaco").samefile(stock / "code.hsaco")
    ai = array("i", (dest / tables.INFER[0]).read_bytes())
    ai_names = (dest / tables.INFER[1]).read_text().splitlines()
    assert [ai_names[i] for i in ai[14:16]] == ["infer", C]
    assert {f.name: f.read_bytes() for f in stock.iterdir()} == orig
    with pytest.raises(ValueError):
        tables.compile_profile(stock, dest, p)


def test_duplicate_infer_custom_conflict(stock, tmp_path):
    # Same exact TN in both DTK tables. Both must use the new solution.
    data = array("i", (stock / tables.CUSTOM[0]).read_bytes())
    offset = 20 * 4 + 15  # Previous NT partition adds 3 columns of 5 fields.
    data[offset : offset + 4] = array("i", [1, 0, 16, 8, 32, 1, 0, -1, 1])
    write_words(stock / tables.CUSTOM[0], data)
    with (stock / tables.CUSTOM[1]).open("a") as f:
        f.write("old_tn\n")
    dest = tmp_path / "private"
    dest.mkdir()
    choices = tables.compile_profile(stock, dest, profile(entry(TN, C)))
    assert choices[TN].priority == "P1"
    assert (dest / tables.CUSTOM[1]).read_text().splitlines()[-1] == C
    assert (dest / tables.INFER[1]).read_text().splitlines()[-1] == C


def test_builtin_small_m_uses_only_confirmed_kernels():
    p = Profile.read(BUILTIN)
    for m in (2, 4, 8, 16):
        for n, k, gsu in (
            (24576, 4096, 4 if m <= 4 else 1),
            (4096, 12288, 8),
            (6144, 4096, 8),
            (4096, 4096, 8 if m < 16 else 1),
        ):
            s = Shape("bf16", "NT", m, n, k)
            choice = p.select(s, stock_exact=True)
            assert choice.priority == "P1"
            assert f"_GSU{gsu}_" in choice.kernel
            assert "GEMV" not in choice.kernel
    # M=16 O kept its verified kernel. A fallback timing is not verification.
    assert "_MT16x16x16_" in p.exact[Shape("bf16", "NT", 16, 4096, 4096)]
    for s in (
        Shape("bf16", "NT", 15, 4096, 4096),
        Shape("bf16", "NT", 16, 4096, 4096, 2),
    ):
        assert p.select(s, True).priority == "P2"
        assert p.select(s, False).priority == "P4"


@pytest.mark.parametrize("lifetime", ["explicit", "owner_gc", "no_owner"])
def test_worker_activation_and_cleanup(stock, monkeypatch, lifetime):
    from types import SimpleNamespace

    props = SimpleNamespace(
        gcnArchName="gfx946:sramecc+:xnack-", multi_processor_count=96
    )

    def properties(dev):
        assert dev == "cuda:1"
        return props

    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(cuda=SimpleNamespace(get_device_properties=properties)),
    )
    monkeypatch.setattr(launcher, "compatible_files", lambda root: root == stock)

    class Owner:
        pass

    owner = None if lifetime == "no_owner" else Owner()
    release = launcher.activate_worker("cuda:1", owner=owner)
    assert callable(release) and release.still_active()
    private = Path(os.environ[launcher.LIBPATH])
    try:
        assert private != stock and (private / tables.CUSTOM[0]).is_file()
        names = set((private / tables.CUSTOM[1]).read_text().splitlines())
        assert set(Profile.read(BUILTIN).exact.values()) <= names
        assert launcher.activate_worker("ignored") is None
        assert os.environ[launcher.LIBPATH] == str(private)
        if lifetime == "owner_gc":
            del owner
            gc.collect()
        else:
            release()
        assert not release.still_active()
        assert not private.exists() and launcher.LIBPATH not in os.environ
    finally:
        # Explicit shutdown after a fallback cleanup must also be safe.
        release()
    assert not private.exists() and launcher.LIBPATH not in os.environ


def _activate_until_process_exit(stock, record):
    from types import SimpleNamespace

    props = SimpleNamespace(gcnArchName="gfx946", multi_processor_count=96)
    sys.modules["torch"] = SimpleNamespace(
        cuda=SimpleNamespace(get_device_properties=lambda device: props)
    )
    launcher.ROOT = stock
    launcher.compatible_files = lambda root: root == stock
    # Keep the ownerless finalizer registered until multiprocessing shutdown.
    release = launcher.activate_worker(0)
    assert release.still_active()
    private = Path(os.environ[launcher.LIBPATH])
    assert (private / tables.CUSTOM[0]).is_file()
    record.write_text(str(private))


def test_worker_exit_releases_private_tables(stock, tmp_path):
    record = tmp_path / "private-path"
    proc = multiprocessing.get_context("spawn").Process(
        target=_activate_until_process_exit, args=(stock, record)
    )
    proc.start()
    try:
        proc.join(timeout=30)
        assert proc.exitcode == 0
        assert not Path(record.read_text()).exists()
    finally:
        if proc.is_alive():
            proc.terminate()
            proc.join()


@pytest.mark.parametrize("override", ["", "/explicit/path"])
def test_worker_p0_bypasses_everything(stock, monkeypatch, override):
    monkeypatch.setenv(launcher.LIBPATH, override)
    monkeypatch.setitem(sys.modules, "torch", None)
    launcher.activate_worker(None)
    assert os.environ[launcher.LIBPATH] == override


def test_worker_guards(stock, monkeypatch):
    from types import SimpleNamespace

    props = SimpleNamespace(gcnArchName="gfx938", multi_processor_count=96)
    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(cuda=SimpleNamespace(get_device_properties=lambda _: props)),
    )
    monkeypatch.setattr(
        launcher, "compatible_files", lambda root: pytest.fail("wrong device")
    )
    launcher.activate_worker(0)
    props.gcnArchName = "gfx946"
    props.multi_processor_count = 48
    launcher.activate_worker(0)
    props.multi_processor_count = 96
    monkeypatch.setattr(launcher, "compatible_files", lambda root: False)
    launcher.activate_worker(0)
    assert launcher.LIBPATH not in os.environ
    monkeypatch.setenv(launcher.PROFILE, "off")
    monkeypatch.setitem(sys.modules, "torch", None)
    launcher.activate_worker(0)
    assert launcher.LIBPATH not in os.environ


def test_replayed_segment_with_holes_and_stock_priority(stock, tmp_path):
    # Only replayed M values can be promoted, even inside the band.
    band = dict(BAND, points=[6, 10, 14])
    p = profile(entry(segment=band))
    assert p.select(NT, True).priority == "P1"
    assert p.select(NT.at(10), False).priority == "P3"
    assert p.select(NT.at(12), False).priority == "P4"
    assert p.select(NT.at(12), True).priority == "P2"
    dest = tmp_path / "private"
    dest.mkdir()
    choices = tables.compile_profile(stock, dest, p)
    assert {s.m: v.priority for s, v in choices.items()} == {
        6: "P2",
        8: "P1",
        10: "P3",
        14: "P2",
    }
    for points in ([], [6, 6], [5], [18], ["10"], [True], None):
        with pytest.raises(ValueError):
            profile(entry(segment=dict(BAND, points=points)))


def test_builtin_segment_priority_and_boundary():
    p = Profile.read(BUILTIN)
    assert not (p.near.keys() & p.exact.keys())
    assert min(s.m for s in p.near) == 288
    for s, anchor in p.near.items():
        assert s.section == ("bf16", "NT") and s.b == 1
        assert anchor == s.at(anchor.x)
        assert p.select(s, False).priority == "P3"
        assert p.select(s, False).kernel == p.exact[anchor]
        assert p.select(s, True).priority == "P2"
        assert p.select(anchor, True).priority == "P1"
        assert p.select(replace(s, b=2), False).priority == "P4"
    down = Shape("bf16", "NT", 288, 4096, 12288)
    assert p.select(down, False).anchor == 272
    assert p.select(down.at(289), False).priority == "P4"
