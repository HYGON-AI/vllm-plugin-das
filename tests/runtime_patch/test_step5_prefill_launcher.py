# SPDX-License-Identifier: Apache-2.0
"""Run the EP8 prefill launcher without loading a model or touching GPUs."""
import json
from pathlib import Path
import shutil
import subprocess

import pytest


@pytest.mark.skipif(not shutil.which("bash"), reason="requires bash")
@pytest.mark.parametrize("profile", ["prefill", "prefill-wasp128", "decode", "decode-perf"])
@pytest.mark.parametrize("dev", [None, "0", "1"])
def test_dualnode_development_routes_stay_local(profile, dev):
    folder = Path(__file__).parents[2] / "scripts/step5_dualnode"
    env = {"PATH": "/usr/bin:/bin", "NODE_RANK": "0",
           "STEP5_CONFIG_FILE": str(folder / "config.env.example")}
    if dev is not None:
        env["VLLM_SERVER_DEV_MODE"] = dev
        env["STEP5_API_HOST"] = "0.0.0.0"
    result = subprocess.run(["bash", str(folder / "serve.sh"), profile, "--dry-run"],
                            env=env, check=True, timeout=15, text=True, capture_output=True)
    host = {None: "192.0.2.1", "0": "0.0.0.0", "1": "127.0.0.1"}[dev]
    assert f"--host {host} --data-parallel-address 192.0.2.1" in result.stdout


@pytest.mark.skipif(not shutil.which("bash"), reason="requires bash")
def test_prefill_restart_reuses_only_the_matching_profile(tmp_path, monkeypatch):
    script = Path(__file__).parents[2] / "benchmarks/step5_pd128/serve_ep8_wasp128_prefill.sh"
    run = tmp_path / "run with spaces"
    library = tmp_path / "library_gfx938"
    library.mkdir()
    (library / "hipblasltExtOpLibrary.dat").touch()
    # Keep the launcher's inputs independent of the developer or CI runner.
    monkeypatch.setenv("STEP5_PORT", "19001")
    env = {
        "PATH": "/usr/bin:/bin",
        "STEP5_PYTHON": "/bin/echo",
        "STEP5_RUN_DIR": str(run),
        "STEP5_MODEL_DIR": str(tmp_path),
        "STEP5_TOKENIZER_DIR": str(tmp_path),
        "STEP5_HIPBLASLT_DIR": str(tmp_path),
        "STEP5_EXPERT_MAP": str(tmp_path),
    }

    def invoke(*args):
        return subprocess.run(["bash", str(script), *args], env=env, capture_output=True,
                              text=True, timeout=15)

    dry_run = invoke("--dry-run")
    assert dry_run.returncode == 0 and not run.exists()
    first = invoke()
    assert first.returncode == 0 and "vllm.entrypoints.cli.main" in first.stdout
    assert "--port 28302" in first.stdout
    config = run / "communication.json"
    assert json.loads(config.read_text()) == json.loads(dry_run.stdout.splitlines()[0])
    stamp = config.stat().st_mtime_ns
    second = invoke()
    assert second.returncode == 0 and first.stdout == second.stdout
    assert config.stat().st_mtime_ns == stamp

    config.write_text('{"version": 2}')
    conflict = invoke()
    assert conflict.returncode != 0 and not conflict.stdout
    assert "communication.json" in conflict.stderr
    assert config.read_text() == '{"version": 2}'
