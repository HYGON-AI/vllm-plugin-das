# SPDX-License-Identifier: Apache-2.0
"""Exercise the launch path without loading a driver or vLLM."""

import hashlib
import os
import sys
from array import array
from pathlib import Path

import pytest

from vllm_hcu import qwen3_vl_rocblas as profile


def test_shape_coverage():
    shapes = [(m, n, k) for m, k, ns, _ in profile.SOLUTIONS for n in ns]
    expected = {
        (m, 2**i, k)
        for m, k in [(4096, 4096), (6144, 4096), (24576, 4096), (4096, 12288)]
        for i in range(9)
    }
    assert len(shapes) == 34
    assert set(shapes) == expected - {(6144, 64, 4096), (4096, 256, 4096)}


@pytest.fixture
def stock(tmp_path, monkeypatch):
    monkeypatch.delenv(profile._PATH, raising=False)
    monkeypatch.setattr(sys, "argv", ["vllm-hcu-qwen3-vl", "serve", "model"])
    monkeypatch.setattr(profile, "_LIBRARY", tmp_path)
    monkeypatch.setattr(profile, "SOLUTIONS", [(4, 8, (2,), "new")])
    (tmp_path / profile._KERNEL).write_bytes(b"kernel")
    monkeypatch.setattr(profile, "_KERNEL_SHA256", hashlib.sha256(b"kernel").hexdigest())
    # Prefix and suffix sections must survive renumbering of BF16 NN.
    other = [1, 1, 1, 1, 3, 4, 1, 0]
    prefix = other * 2
    header = [3, 2, 1, 3, 4, 8, 1, 2, 4]
    data = array("i", prefix + header + [0, 0, 1] + other).tobytes()
    names = b"a\nb\nkeep\nlast\ntail\n"
    (tmp_path / profile._DATA).write_bytes(data)
    (tmp_path / profile._NAMES).write_bytes(names)
    original = profile._hashes(data, names)
    header[1] = 3
    tuned = array("i", prefix + header + [0, 1, 2] + other).tobytes()
    expected = b"a\nb\nkeep\nnew\nlast\ntail\n"
    monkeypatch.setattr(profile, "_PROFILES", {original: profile._hashes(tuned, expected)})
    return tmp_path, tuned, expected


def test_private_table_lifetime(stock, monkeypatch):
    root, data, names = stock
    paths = []

    def serve():
        path = Path(os.environ[profile._PATH])
        paths.append(path)
        assert (path / profile._DATA).read_bytes() == data
        assert (path / profile._NAMES).read_bytes() == names
        kernel = "Kernels.so-000-gfx946.hsaco"
        assert (path / kernel).samefile(root / kernel)
        raise SystemExit(2)

    monkeypatch.setattr(profile, "_run_vllm", serve)
    with pytest.raises(SystemExit):
        profile.main()
    assert not paths[0].exists()
    assert profile._PATH not in os.environ
    assert profile._hashes(
        (root / profile._DATA).read_bytes(), (root / profile._NAMES).read_bytes()
    ) in profile._PROFILES


def test_override_and_version_guard(stock, monkeypatch):
    monkeypatch.setattr(profile, "_run_vllm", lambda: os.getenv(profile._PATH))
    monkeypatch.setenv(profile._PATH, "/existing")
    assert profile.main() == "/existing"
    monkeypatch.delenv(profile._PATH)
    (stock[0] / profile._DATA).write_bytes(b"another release")
    assert profile.main() is None


def test_mixed_kernel_release_keeps_system_defaults(stock, monkeypatch):
    (stock[0] / profile._KERNEL).write_bytes(b"other release")
    monkeypatch.setattr(profile, "_run_vllm", lambda: os.getenv(profile._PATH))
    assert profile.main() is None


def test_non_serve_skips_profile(stock, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["vllm-hcu-qwen3-vl", "--help"])
    monkeypatch.setattr(profile, "_run_vllm", lambda: os.getenv(profile._PATH))
    assert profile.main() is None


def test_reject_unexpected_output(stock, monkeypatch):
    original = next(iter(profile._PROFILES))
    monkeypatch.setitem(profile._PROFILES, original, original)
    with pytest.raises(RuntimeError, match="Unexpected Qwen3-VL"):
        profile.main()
    assert profile._PATH not in os.environ


def test_installed_gfx946_profile(tmp_path):
    root = profile._LIBRARY
    if not (root / "Kernels.so-000-gfx946.hsaco").is_file():
        pytest.skip("requires the gfx946 DTK installation")
    files = (profile._DATA, profile._NAMES)
    if not all((root / name).is_file() for name in files):
        pytest.skip("requires DTK inference tables")
    data, names = ((root / name).read_bytes() for name in files)
    if profile._hashes(data, names) not in profile._PROFILES:
        pytest.skip("requires the measured DTK 27.04 profile")
    assert profile._prepare(root, tmp_path)
