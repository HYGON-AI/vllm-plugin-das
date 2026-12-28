# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Keep CPU profile contracts and gfx938 allocator/numeric checks in CI."""
import importlib.util
from pathlib import Path


def test_decode_profile_regressions_have_separate_portable_and_gfx938_tiers():
    root = Path(__file__).resolve().parents[2]
    spec = importlib.util.spec_from_file_location('decode_profile_ci', root / 'tools/run_v036_ci.py')
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    portable = runner.test_files('portable')
    device = runner.test_files('device')
    gfx938 = runner.test_files('device-gfx938')

    for name in ('test_tra114_regressions.py', 'test_fp4_pcp_workspace.py',
                 'test_v41_indexer_review_fixes.py'):
        assert 'tests/vllm036/' + name in portable
    numeric = 'tests/vllm036/gfx938/test_decode_profile_qkv_hcu.py'
    assert numeric not in portable and numeric not in device
    assert numeric in gfx938
