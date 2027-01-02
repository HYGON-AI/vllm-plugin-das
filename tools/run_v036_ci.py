"""Run the v0.36 source or installed-device tier; never invoke legacy suites.

The source tier is intentionally limited to AST/packaging, not the entire
portable/lifecycle matrix. Device results must contain no skips or xfails.
Installed tiers default to one Inductor compiler thread; explicit overrides
remain available, and torch.compile and Graph coverage are unchanged.
"""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor
import ast
from hashlib import sha256
from itertools import product
import json
import os
from pathlib import Path
import runpy
import shutil
import tempfile
import subprocess
import sys
from time import monotonic
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
SOURCE_TESTS = ['tests/vllm036/test_qwq_source_contract.py',
                'tests/vllm036/test_review_skill.py',
                'tests/vllm036/test_ci_release_version.py',
                'tests/vllm036/test_vllm_036_contract.py',
                'tests/vllm036/test_e4m3_scale_fixture.py',
                'tests/vllm036/test_package_boundary.py',
                'tests/vllm036/test_glm4_nn_admission.py']
PUBLIC_SELECTOR_TEST = 'tests/vllm036/test_flash_public_selector.py'
PUBLIC_SELECTOR_CASES = ('normal', 'optional', 'required', 'commit',
                         'foreign-before', 'duplicate', 'clear', 'foreign',
                         'config', 'fork', 'spawn')


MULTI_HCU_TESTS = {
    'ct-fp8-ep8': (8, 'tests/vllm036/multigpu/test_ct_fp8_ep8.py'),
    'ct-int8-ep8': (8, 'tests/vllm036/multigpu/test_ct_int8_ep8.py'),
    'ct-w4a8-ep8': (8, 'tests/vllm036/multigpu/test_ct_w4a8_ep8.py'),
    'gfx938-cp2': (2, 'tests/vllm036/multigpu/test_hy4_cp_gather_multigpu.py'),
    'gfx938-dp8': (8, 'tests/vllm036/multigpu/test_dsv4_decode_dp8.py'),
    'w4a8-megamoe-ep8': (8, 'tests/vllm036/multigpu/test_w4a8_megamoe_ep8.py'),
}
# Expected pytest node names per process. A successful, filtered run cannot
# stand in for either direction of CP2 or for the required kernel on a rank.
MULTI_HCU_CASES = {
    'ct-fp8-ep8': ('test_ct_fp8_ep8',),
    'ct-int8-ep8': ('test_ct_int8_ep8',),
    'ct-w4a8-ep8': ('test_ct_w4a8_ep8',),
    'gfx938-cp2': (
        'test_cp_gather_uses_cache_device_stream[0-1]',
        'test_cp_gather_uses_cache_device_stream[1-0]',
        'test_cp_gather_rejects_mixed_devices[dst]',
        'test_cp_gather_rejects_mixed_devices[block_table]',
        'test_cp_gather_rejects_mixed_devices[workspace_starts]',
    ),
    'gfx938-dp8': ('test_flash_decode_dp8_transport',),
    'w4a8-megamoe-ep8': ('test_w4a8_megamoe_ep8',),
}
QUALIFICATION = {f'qualify-{arch}': arch
                 for arch in ('gfx928', 'gfx92a', 'gfx936', 'gfx938', 'gfx946')}
DEVICE_ARCH = {'device': 'gfx936', 'device-gfx938': 'gfx938', **QUALIFICATION}
DEVICE_TIERS = (*DEVICE_ARCH, *MULTI_HCU_TESTS)
MIXED_GFX938_TESTS = ('tests/vllm036/test_hy4_standalone_gate_flags.py',
                      'tests/vllm036/test_hy41_flash.py',
                      'tests/vllm036/test_pcp_short_extend.py',
                      'tests/vllm036/test_minimax31_prefill_gpu.py',
                      'tests/vllm036/test_minimax31_shared_w8a8_gpu.py',
                      'tests/vllm036/test_minimax31_online_markov.py',
                      'tests/vllm036/test_dsv4_decode.py',
                      'tests/vllm036/test_dsv4_prefill.py',
                      'tests/vllm036/test_dsv4_slimquant.py',
                      'tests/vllm036/test_hy4_dfly_synthetic_config.py')
DFLY_QUERY_TEST = 'tests/models/hy_v4/test_flash_dfly_expanded_query.py'
HY4_GFX938_TESTS = ('tests/vllm036/test_hy4_fused_routing_padding_gpu.py',
                    'tests/vllm036/test_hy4_native_activation_hint_gpu.py',
                    'tests/vllm036/test_hy4_persistent_native_activation_gpu.py')
INT8_DEVICE_TESTS = ('tests/vllm036/test_aiter_int8_public_hcu.py',
                    'tests/vllm036/test_aiter_ct_w4a8_tp_hcu.py',
                    'tests/vllm036/test_ct_int8_ll_hcu.py',
                    'tests/vllm036/test_slimquant_situ_hcu.py',
                    'tests/vllm036/test_aiter_int8_ct_graph_hcu.py',
                    'tests/vllm036/test_dsv41_megamoe_staging_hcu.py',
                    'tests/vllm036/test_v41_int8_projections_hcu.py')
E4M3_ATTENTION_TEST = 'tests/vllm036/test_e4m3_attention_hcu.py'
ATTENTION_DEVICE_TESTS = ('tests/vllm036/test_flash_attention_hcu.py',
                          'tests/vllm036/test_flash_batch_invariance_hcu.py',
                          'tests/vllm036/test_paged_attention_hcu.py',
                          'tests/vllm036/test_dense_varlen_hcu.py',
                          'tests/vllm036/test_curated_branch_opts_hcu.py',
                          'tests/vllm036/test_glm_loop_sparse_hcu.py',
                          'tests/vllm036/test_ling_csa_hcu.py',
                          E4M3_ATTENTION_TEST,
                          'tests/vllm036/test_core_hisparse_hcu.py',
                          'tests/vllm036/test_qwen4_qsa_hcu.py')
QWEN_DEVICE_TESTS = ('tests/vllm036/test_gdn_prefill_hcu.py',
                     'tests/vllm036/test_gdn_decode_hcu.py',
                     'tests/vllm036/test_gdn_lifecycle_hcu.py',
                     'tests/vllm036/test_gdn_conv1d_hcu.py',
                     'tests/vllm036/test_gemma_rms_norm_hcu.py',
                     'tests/vllm036/test_rms_norm_gated_hcu.py')
DENSE_DEVICE_TESTS = ('tests/vllm036/test_distill_qwen_dense_hcu.py',
                      'tests/vllm036/test_nn_sharded_export.py',
                      'tests/vllm036/test_curated_wave5_hcu.py')


def _has_hcu_contracts(path):
    """Read marker declarations without importing portable test modules."""
    tree = ast.parse(path.read_text(encoding='utf-8'), filename=str(path))
    def marked(value):
        return any(isinstance(node, ast.Attribute)
                   and ast.unparse(node) == 'pytest.mark.hcu'
                   for node in ast.walk(value))
    for owner in [tree, *(node for node in ast.walk(tree) if isinstance(node, ast.ClassDef))]:
        for node in owner.body:
            if isinstance(node, ast.Assign) and any(
                isinstance(target, ast.Name) and target.id == 'pytestmark'
                for target in node.targets
            ) and marked(node.value):
                return True
    return any(any(marked(decorator) for decorator in node.decorator_list)
               for node in ast.walk(tree)
               if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)))


EXTERNAL_INPUTS = {
    'tests/vllm036/test_v41_int8_projections_hcu.py': 'DSV41_W4A8_CHECKPOINT',
    'tests/vllm036/gfx938/test_hy4_ihc_launch_gpu.py': 'RUN_HCU_HY4_IHC_GPU',
    'tests/vllm036/test_hy4_standard_pd_proxy.py': 'HY4_PD_PROXY_PATH',
}


def selected_files(tier, environment):
    """External assets are opt-in. Invalid configured paths must still fail."""
    files = test_files(tier)
    if tier == 'source' and environment.get('HCU_ADAPTER_SOURCE_ROOT'):
        # Catch missing installer fixtures before scheduling the installed tier.
        files = [*files,
                 'tests/vllm036/test_extension.py::test_activation_accepts_the_vllm_036_release_line',
                 'tests/vllm036/test_extension.py::test_repeated_and_concurrent_activation_registers_capability_once']
    if tier == 'source' and environment.get('HY4_PD_PROXY_PATH'):
        files = [*files, 'tests/vllm036/test_hy4_standard_pd_proxy.py']
    for name, key in EXTERNAL_INPUTS.items():
        if name in files and not environment.get(key):
            print(f'{tier}: {name} requires {key}', file=sys.stderr)
            files.remove(name)
    return files


def test_files(tier):
    if tier in QUALIFICATION:
        # Fixed acceptance criteria independent of the candidate's dispatch table.
        arch = QUALIFICATION[tier]
        nodes = [
            'test_rms_norm_hcu.py::test_core_rms_norm_changed_input_graph',
            'test_flash_attention_hcu.py::test_hcu_writer_and_vendor_varlen_replay_with_changed_graph_inputs',
            ('test_e5m2_scales_hcu.py::test_nonunit_attention_changed_graph_inputs'
             if arch in ('gfx928', 'gfx936') else
             'test_e4m3_attention_hcu.py::test_native_e4m3_writer_reader_graph'),
        ]
        if arch != 'gfx928':
            nodes.append('test_aiter_int8_hcu.py::test_aiter_int8_matches_triton_and_replays_graph')
        selectors = ['tests/vllm036/' + node for node in nodes]
        if arch in ('gfx936', 'gfx938'):
            selectors.append(DFLY_QUERY_TEST + '::test_expanded_512_target_queries')
        return selectors
    if tier in MULTI_HCU_TESTS:
        return [MULTI_HCU_TESTS[tier][1]]
    if tier == 'source':
        return SOURCE_TESTS
    directory = ROOT / 'tests/vllm036'
    if tier == 'device-gfx938':
        directory = directory / 'gfx938'
    candidates = sorted(directory.glob('test_*.py'))
    if tier != 'device-gfx938':
        candidates = [p for p in candidates if p.relative_to(ROOT).as_posix() not in HY4_GFX938_TESTS]
    if tier == 'device':
        # The dedicated E4M3 writer is for gfx938. Keep cross-format
        # numerical controls in the shared paged-attention suite.
        candidates = [p for p in candidates if p != ROOT / E4M3_ATTENTION_TEST]
        candidates.extend(sorted((directory / 'gfx936').glob('test_*.py')))
    if tier == 'device-gfx938':
        # These installed INT8, attention, GDN and dense contracts admit both HCU
        # targets. Retain gfx938's own DeepGEMM suite as well.
        candidates.extend(ROOT / name for name in (
                          *INT8_DEVICE_TESTS, *ATTENTION_DEVICE_TESTS,
                          *QWEN_DEVICE_TESTS, *DENSE_DEVICE_TESTS,
                          *MIXED_GFX938_TESTS, *HY4_GFX938_TESTS)
                          if (ROOT / name).is_file())
    if tier in ('device', 'device-gfx938') and (ROOT / DFLY_QUERY_TEST).is_file():
        candidates.append(ROOT / DFLY_QUERY_TEST)
    return [p.relative_to(ROOT).as_posix()
            for p in candidates
            if p.relative_to(ROOT).as_posix() != PUBLIC_SELECTOR_TEST
            and (_has_hcu_contracts(p) if tier in DEVICE_TIERS
                 else not p.name.endswith('_hcu.py'))]


def _vllm_release(raw_version):
    """Use the installed Plugin's PEP 440 dependency for installed tiers."""
    # Keep source-tier and stdlib-only selection imports dependency-free.
    from packaging.version import Version

    version = Version(raw_version)
    if version.epoch != 0:
        raise ValueError('vLLM version must have an epoch of zero')
    return version.release


def _run_public_selector_cases(environment):
    for case in PUBLIC_SELECTOR_CASES:
        subprocess.run([sys.executable, '-B', str(ROOT / PUBLIC_SELECTOR_TEST), case],
                       env=environment, cwd=ROOT, check=True)


# These fixtures live outside the directory enumerated by the portable runner.
PORTABLE_AUXILIARY = (
    'README.md', 'README.zh-CN.md', 'adapter_extension/README.md', 'setup.py',
    'tests/fixtures/artifacts.py',
    'skills/upgrading-vllm-hcu-upstream-first/references/glm4-linear-nn.md',
    'skills/vllm-hcu-mr-review/scripts/mr_review.py',
    # These portable tests read sources directly, outside the installed wheel.
    'benchmarks/minimax31/compare.py',
    'benchmarks/minimax31/prefill_schedule_audit.py',
    'benchmarks/minimax31/qualify_projections.py',
    'experiments/hy4_tp8/serve_tp8.sh',
    'experiments/kimi31_slimquant_preload/plan_small_fixture.py',
    'experiments/kimi31_slimquant_preload/materialize_small_fixture.py',
    'vllm_hcu/models/hy_v4_flash/hisparse.py',
    'vllm_hcu/models/hy_v4_flash/nvidia/dfly_speculator.py',
    'docker/Dockerfile.v036-ci-candidate',
)


def _check_portable_inputs():
    """Catch partial copies before installing the wheel, also in a git archive."""
    hint = ('Extract git archive HEAD on Linux from the intended revision. '
            'Keep tracked *.log files and symlinks.')

    def read(relative):
        path = ROOT / relative
        if not path.is_file() or not path.stat().st_size:
            raise ValueError(f'Missing or empty portable input {relative}. {hint}')
        return path.read_bytes().replace(b'\r\n', b'\n')

    for module in (*SOURCE_TESTS, PUBLIC_SELECTOR_TEST, *PORTABLE_AUXILIARY):
        read(module)
    # Published QwQ runs are frozen. Bind each filename to its contents so
    # even a nonempty log copied from the other run fails without Git metadata.
    evidence = Path('docs/validation/qwq32b-v033')
    required = {f'{host}/{name}' for host in ('811', 'nmz10')
                for name in ('command.sh', 'humaneval.json', 'shutdown-tail.log',
                             'source-runtime.json', 'startup.log', 'task_config.yaml')}
    for line in read(evidence / 'SHA256SUMS').decode('ascii').splitlines():
        expected, _, name = line.partition('  ')
        if name not in required:
            raise ValueError(f'Invalid or duplicate QwQ entry in {evidence}/SHA256SUMS. {hint}')
        required.remove(name)
        if sha256(read(evidence / name)).hexdigest() != expected:
            raise ValueError(f'Wrong QwQ evidence in {evidence / name}. {hint}')
    if required:
        raise ValueError(f'Incomplete {evidence}/SHA256SUMS: {sorted(required)}. {hint}')
    source = Path('adapter_extension/src')
    alias = source / 'triton_tmp_dir/minimax31_prefill_triton.py'
    owner = source / 'hcu_vllm_das/parallel' / alias.name
    if read(alias) != read(owner):
        raise ValueError(f'Wrong portable input {alias}, expected the contents of {owner}. {hint}')


def _installed_vllm(environment):
    """Resolve metadata and source in the same interpreter/env/cwd as pytest.

    Querying a spec does not import the framework. A tagged record tolerates
    unrelated startup logging without accepting ambiguous probe output.
    """
    marker = 'HCU_V036_INSTALLED_PROBE='
    script = '''\
import importlib.metadata
import importlib.util
import json
spec = importlib.util.find_spec('vllm')
print('HCU_V036_INSTALLED_PROBE=' + json.dumps({
    'version': importlib.metadata.version('vllm'),
    'origin': None if spec is None else spec.origin,
}))
'''
    result = subprocess.run([sys.executable, '-B', '-c', script], env=environment,
                            cwd=ROOT, check=True, stdout=subprocess.PIPE, text=True)
    records = [line[len(marker):] for line in result.stdout.splitlines()
               if line.startswith(marker)]
    if len(records) != 1:
        raise ValueError('installed vLLM probe must return exactly one identity')
    identity = json.loads(records[0])
    if not identity['origin']:
        raise ValueError('installed image must provide an importable vLLM package')
    return identity['version'], str(Path(identity['origin']).resolve().parent.parent)


def _stage_plugin(project, destination):
    """Do not reuse setuptools output from an older checkout, even with newer mtimes."""
    shutil.copytree(project, destination, ignore=shutil.ignore_patterns(
        'build', 'dist', '*.egg-info', '__pycache__', '*.pyc', '.pytest_cache',
    ))


def _verify_plugin_sources(source, installed):
    if source.resolve() == installed.resolve():
        raise ValueError('CI imported the checkout instead of the installed plugin')
    def modules(root):
        return {path.relative_to(root) for path in root.rglob('*.py')}

    expected, actual = modules(source), modules(installed)
    changed = {path for path in expected & actual
               if (source / path).read_bytes() != (installed / path).read_bytes()}
    differences = sorted((expected ^ actual) | changed)
    if not expected or differences:
        raise ValueError(f'installed plugin differs from checkout: {differences[:10]}')
    print(f'Verified {len(expected)} installed Plugin Python modules', flush=True)


def _install_plugin(environment):
    project = ROOT / 'adapter_extension'
    with tempfile.TemporaryDirectory(prefix='hcu-plugin-') as temporary:
        staged = Path(temporary) / project.name
        _stage_plugin(project, staged)
        subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-deps',
                        '--no-build-isolation', '--force-reinstall', str(staged)],
                       env=environment, cwd=ROOT, check=True)
    probe = (
        "from importlib.util import find_spec; "
        "print('PLUGIN_ORIGIN=' + find_spec('hcu_vllm_das').origin)"
    )
    result = subprocess.run([sys.executable, '-B', '-c', probe], env=environment,
                            cwd=ROOT, check=True, stdout=subprocess.PIPE, text=True)
    origin, = [line.removeprefix('PLUGIN_ORIGIN=') for line in result.stdout.splitlines()
               if line.startswith('PLUGIN_ORIGIN=')]
    _verify_plugin_sources(project / 'src/hcu_vllm_das', Path(origin).parent)


def validate_result(path):
    root = ET.parse(path).getroot()
    cases = list(root.iter('testcase'))
    if not cases or any(c.find(tag) is not None for c in cases
                        for tag in ('skipped', 'failure', 'error')):
        raise ValueError('empty, skipped/xfail, failed or errored v0.36 tier; not a pass')
    return root


def _qualification_params(module):
    """Independent wheel contract using real values, including opaque pytest IDs."""
    if module == 'test_rms_norm_hcu.py':
        return [{}]
    if module == 'test_aiter_int8_hcu.py':
        return [dict(m=m) for m in (1, 16, 128)]
    if module == Path(DFLY_QUERY_TEST).name:
        return [dict(speculative_tokens=k, case=case, window=window, mrope=mrope)
                for k, case, window, mrope in product(
                    (5, 7), ('short_prefill', 'padding_profile', 'mixed_boundary'),
                    (0, 128), (False, True))]
    layout_key = 'layout'
    if module == 'test_flash_attention_hcu.py':
        layout_key = 'layout_name'
        variants = [dict(explicit_kv_dtype=flag) for flag in (False, True)]
    elif module == 'test_e5m2_scales_hcu.py':
        variants = [dict(nq=nq, scale_multiplier=scale)
                    for nq, scale in product(((3, 11), (1, 1)), (1.0, 0.001))]
    elif module == 'test_e4m3_attention_hcu.py':
        shapes = ((8, 2, 64), (8, 2, 128), (8, 2, 192), (8, 2, 256), (32, 4, 128))
        queries = (((3, 11), False, True), ((1, 1), False, False), ((1, 1), False, True),
                   ((3, 11), True, True), ((0, 14), True, True))
        variants = [dict(heads=h, kv_heads=k, dim=d, nq=nq, chunked=chunk, wants_lse=lse)
                    for (h, k, d), (nq, chunk, lse) in product(shapes, queries)]
    else:
        raise ValueError(f'unknown qualification module: {module}')
    return [{**params, layout_key: layout, 'dtype': dtype}
            for params, layout, dtype in product(variants, ('LBHNC', 'LBNHC'),
                                                 ('torch.bfloat16', 'torch.float16'))]


def validate_qualification(items, selectors):
    """Check the parameter grid before matching collected IDs against JUnit."""
    def identity(selector, params):
        return selector, json.dumps(params, default=str, sort_keys=True)

    expected = {identity(selector, params) for selector in selectors
                for params in _qualification_params(Path(selector.split('::')[0]).name)}
    actual = [identity(item.nodeid.split('[', 1)[0],
                       item.callspec.params if hasattr(item, 'callspec') else {})
              for item in items]
    if len(actual) != len(expected) or set(actual) != expected:
        missing = sorted(expected - set(actual))[:2]
        raise ValueError(f'missing, duplicate or unexpected qualification case: '
                         f'expected {len(expected)}, collected {len(actual)}, missing {missing}')


# Keep import-heavy subprocess suites in separate interpreters. Other files
# retain their original order and shared fixture scope in a single group.
_SLOW_SUITES = (
    ('aiter_int8_publication',),
    ('aiter_int8_architecture', 'v41_static_eplb', 'glm4_nn_cache'),
    ('hyv4_flash_config_cpu', 'step5_config_cpu', 'prefill_delayer',
     'pr_boundary_regressions', 'hyv4_flash_core_moe'),
)


def portable_groups(files, workers):
    if workers == 1:
        return [files]
    groups = [[] for _ in range(workers)]
    buckets = {f'tests/vllm036/test_{name}.py': index % workers
               for index, suite in enumerate(_SLOW_SUITES) for name in suite}
    for path in files:
        groups[buckets.get(path, len(_SLOW_SUITES) % workers)].append(path)
    return [g for g in groups if g]


def portable_args(environment, files):
    """Keep external live-swap checks visible without skipping CPU coverage."""
    args = ['-m', 'not hcu']
    lifecycle = 'tests/vllm036/test_tra176a_undo_lifecycle.py'
    scatter = ('tests/vllm036/test_tra176b_scatter_pages_cpu.py'
               '::test_rsibox_swap_lifecycle_and_zero_uneven_witness')
    if lifecycle in files and not (environment.get('VLLM_HCU_BASE_ROOT')
                                   or environment.get('RSIBOX_ROOT')):
        print(f'External RSIbox check requires VLLM_HCU_BASE_ROOT: {lifecycle}',
              file=sys.stderr)
        args.append('--deselect=' + lifecycle)
    if scatter.split('::', 1)[0] in files and not environment.get('RSIBOX_LIVELAB') and not any(
            (parent / 'rsibox/core/livelab/kernel/swap.py').is_file()
            for parent in ROOT.parents):
        print(f'External RSIbox check requires RSIBOX_LIVELAB: {scatter}',
              file=sys.stderr)
        args.append('--deselect=' + scatter)
    return args


def run_portable_tests(files, environment, junit, workers):
    groups = portable_groups(files, workers)
    if len(groups) == 1:
        return run_pytest(files, portable_args(environment, files), environment, junit, 'portable')

    def launch(index, group, path):
        return run_pytest(group, portable_args(environment, group), environment, path,
                          f'portable-{index}')

    return _run_shards('portable', groups, junit, launch)


def device_ids(environment, visible, workers):
    """Use container ordinals, never re-index or widen a scheduler's outer mask."""
    if workers > len(visible):
        raise ValueError(f'--device-workers={workers} exceeds {len(visible)} visible HCUs')
    for key in ('ROCR_VISIBLE_DEVICES', 'GPU_DEVICE_ORDINAL'):
        if key in environment:
            raise ValueError(f'--device-workers cannot safely remap {key}; use one worker')
    masks = {environment[k] for k in ('HIP_VISIBLE_DEVICES', 'CUDA_VISIBLE_DEVICES')
             if k in environment}
    if len(masks) > 1:
        raise ValueError('--device-workers requires matching HIP and CUDA visibility masks')
    mask = next(iter(masks), None)
    first = mask.split(',')[0] if mask is not None else '0'
    start = int(first) if first.isascii() and first.isdecimal() else 0
    ids = [str(start + i) for i in range(len(visible))]
    if mask is not None and mask != ','.join(ids):
        raise ValueError('--device-workers requires a contiguous numeric mask matching visible HCUs')
    return ids[:workers]


def device_groups(files, workers):
    """Keep parametrized CT Graph subprocesses off the other device workers."""
    if len(files) < workers or len(files) != len(set(files)):
        raise ValueError('expected distinct device files and at least one per worker')
    heavy = 'tests/vllm036/test_aiter_int8_ct_graph_hcu.py'
    if workers > 1 and heavy in files:
        rest = [path for path in files if path != heavy]
        return [[heavy]] + [rest[i::workers - 1] for i in range(workers - 1)]
    return [files[i::workers] for i in range(workers)]


def run_device_tests(files, markers, environment, junit, tier, ids):
    groups = device_groups(files, len(ids))

    def launch(index, group, path):
        label = f'{tier}-{index}'
        env = dict(environment, HIP_VISIBLE_DEVICES=ids[index], CUDA_VISIBLE_DEVICES=ids[index],
                   PYTHONDONTWRITEBYTECODE='1')
        cache = path.with_suffix('')
        for key in ('TRITON_CACHE_DIR', 'TORCHINDUCTOR_CACHE_DIR', 'TORCH_EXTENSIONS_DIR',
                    'VLLM_CACHE_ROOT', 'XDG_CACHE_HOME'):
            env[key] = str(cache / key)
        args = [*markers, '-p', 'tools.run_v036_ci', '-o', f'junit_suite_name={label}']
        print(f'{label}: HCU {ids[index]}, {len(group)} files', flush=True)
        return run_pytest(group, args, env, path, label)

    return _run_shards(tier, groups, junit, launch)


def _device_tier(config):
    label = config.getini('junit_suite_name')
    return label if label in DEVICE_ARCH else label.rsplit('-', 1)[0]


def pytest_sessionstart(session):
    """Keep the serial allocation intact and recheck isolated device workers."""
    tier = _device_tier(session.config)
    visible = _visible_arches()
    if set(visible) != {DEVICE_ARCH[tier]}:
        raise ValueError(f'{tier}: unexpected visible architectures: {visible}')
    if session.config.getini('junit_suite_name') != tier and len(visible) != 1:
        raise ValueError('device shard must see exactly one HCU of the selected architecture')


def _device_file_progress(session, path=None):
    """Report file boundaries even if a timeout prevents the final JUnit write."""
    previous, started = getattr(session, '_v036_file', (None, None))
    if path == previous:
        return
    tier = session.config.getini('junit_suite_name')
    now = monotonic()
    if previous:
        print(f'\n{tier} done {previous} {now - started:.1f}s', flush=True)
    if path:
        print(f'{tier} start {path}', flush=True)
    session._v036_file = path, now


def pytest_runtest_protocol(item):
    _device_file_progress(item.session, item.nodeid.partition('::')[0])


def pytest_sessionfinish(session):
    _device_file_progress(session)


def pytest_deselected(items):
    # A shared file can legitimately contain only other-architecture HCU
    # tests. CPU-only items cannot excuse a missing hardware module.
    for item in items:
        if item.get_closest_marker('hcu') is None:
            continue
        tier = _device_tier(item.config)
        excluded = {'device': 'gfx938', 'device-gfx938': 'kv_e5m2'}.get(tier)
        if not excluded or item.get_closest_marker(excluded) is None:
            raise ValueError(f'unexpected deselection of device test {item.nodeid}')
        item.config.__dict__.setdefault('_v036_other_arch', set()).add(item.nodeid.split('::')[0])


def pytest_collection_finish(session):
    # Use the very same pytest's JUnit naming, including opaque parameter IDs.
    from _pytest.junitxml import mangle_test_address

    tier = _device_tier(session.config)
    if tier in QUALIFICATION:
        validate_qualification(session.items, test_files(tier))
    names = [mangle_test_address(item.nodeid) for item in session.items]
    path = Path(session.config.option.xmlpath)
    excluded = getattr(session.config, '_v036_other_arch', set())
    if excluded:
        path.with_suffix('.excluded.json').write_text(json.dumps(sorted(excluded)))
    path.with_suffix('.json').write_text(json.dumps(
        [['.'.join(parts[:-1]), parts[-1]] for parts in names]))


def _check_device_cases(path, root, files):
    expected = json.loads(path.with_suffix('.json').read_text())
    actual = [[case.get('classname', ''), case.get('name', '')] for case in root.iter('testcase')]
    modules = {f: f.removesuffix('.py').replace('/', '.') + '.'
               for f in (node.split('::', 1)[0] for node in files)}
    covered = {f for f, prefix in modules.items()
               if any((module + '.').startswith(prefix) for module, _ in actual)}
    excluded = path.with_suffix('.excluded.json')
    other_arch = set(json.loads(excluded.read_text())) if excluded.exists() else set()
    if (not isinstance(expected, list) or not expected
            or set(modules) - covered - other_arch
            or any(not name or not (module + '.').startswith(tuple(modules.values()))
                   for module, name in actual)
            or len(set(map(tuple, actual))) != len(actual)
            or sorted(actual, key=str) != sorted(expected, key=str)):
        raise ValueError(f'{path.name}: missing, duplicate or unexpected device case')


def _run_shards(tier, groups, junit, launch):
    # Fresh paths prevent a crashed shard from appearing to pass on a rerun.
    junit.unlink(missing_ok=True)
    with tempfile.TemporaryDirectory(dir=junit.parent, prefix=tier + '-') as tmp:
        paths = [Path(tmp) / f'{i}.xml' for i in range(len(groups))]
        with ThreadPoolExecutor(max_workers=len(groups)) as pool:
            futures = [pool.submit(launch, i, group, paths[i]) for i, group in enumerate(groups)]
        # Preserve diagnostics for every finished shard, even on a failure.
        suites = ET.Element('testsuites')
        for i, path in enumerate(paths):
            try:
                report = ET.parse(path).getroot()
                if report.tag not in ('testsuite', 'testsuites'):
                    raise ValueError(f'Unexpected JUnit root: {report.tag}')
                if report.find('.//testcase') is None:
                    raise ValueError(f'Empty {tier} shard')
                suites.extend([report] if report.tag == 'testsuite' else report)
                if tier != 'portable':
                    status = futures[i].result()
                    if status:
                        raise ValueError(f'pytest exited with status {status}')
            except (OSError, ET.ParseError, ValueError) as error:
                suite = ET.SubElement(suites, 'testsuite', name=f'{tier}-{i}',
                                      tests='1', errors='1')
                case = ET.SubElement(suite, 'testcase', name='shard-report')
                ET.SubElement(case, 'error', message=str(error))
        ET.ElementTree(suites).write(junit, encoding='utf-8', xml_declaration=True)
        validate_result(junit)
        codes = [f.result() for f in futures]
        return next((code for code in codes if code), 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tier', choices=('source', 'portable', *DEVICE_TIERS), required=True)
    parser.add_argument('--list', action='store_true')
    parser.add_argument('--junit', type=Path, default=Path('v036-results.xml'))
    parser.add_argument('--parallel-portable-junit', type=Path,
                        help='Run portable and gfx936 suites against one installation')
    parser.add_argument('--portable-workers', type=int, choices=range(1, 5), default=1,
                        help='Isolated portable pytest processes per installation')
    parser.add_argument('--device-workers', type=int, choices=range(1, 9),
                        help='Isolated single-HCU pytest processes, one per visible device (default 1)')
    args = parser.parse_args()
    if args.device_workers is not None and (args.list or args.tier not in ('device', 'device-gfx938')):
        parser.error('--device-workers requires --tier device or device-gfx938 without --list')
    if args.portable_workers > 1 and (
            args.list or (args.tier != 'portable' and args.parallel_portable_junit is None)):
        parser.error('--portable-workers requires a portable run')
    if args.parallel_portable_junit is not None:
        if args.tier != 'device' or args.list:
            parser.error('parallel portable requires --tier device without --list')
        if args.junit.resolve() == args.parallel_portable_junit.resolve():
            parser.error('device and portable reports must be distinct')
    if not args.list and (args.tier in DEVICE_TIERS or args.tier == 'portable'):
        # Architecture and installation checks can fail before pytest starts.
        args.junit.unlink(missing_ok=True)
        if args.parallel_portable_junit:
            args.parallel_portable_junit.unlink(missing_ok=True)
    files = selected_files(args.tier, os.environ)
    if args.list:
        print(json.dumps(files)); return 0
    # DFly lives outside tests/vllm036. A partial archive would silently
    # shrink the device tier or fail qualification only after installation.
    if args.tier in ('device', 'device-gfx938', 'qualify-gfx936', 'qualify-gfx938'):
        path = ROOT / DFLY_QUERY_TEST
        if not path.is_file() or not _has_hcu_contracts(path):
            raise ValueError(f'Missing HCU test {DFLY_QUERY_TEST}. Extract the complete git archive.')
    if not files:
        raise ValueError('v0.36 suite is empty')
    # Pytest normally creates these directories, but isolated workers need them first.
    for report in (args.junit, args.parallel_portable_junit):
        if report is not None:
            report.parent.mkdir(parents=True, exist_ok=True)
    ids = None
    if args.tier in DEVICE_ARCH:
        expected = DEVICE_ARCH[args.tier]
        visible = _visible_arches()
        if set(visible) != {expected}:
            raise ValueError(f'{args.tier} requires {expected}, visible architectures: {visible}')
        print(f'{args.tier}: visible architectures: {visible}', flush=True)
        if (args.device_workers or 1) > 1:
            ids = device_ids(os.environ, visible, args.device_workers)
    if args.tier == 'portable' or args.parallel_portable_junit is not None:
        _check_portable_inputs()
    environment = dict(os.environ)
    # Inherited selectors and explicitly requested pytest plugins run before
    # collection ends, even with entry-point autoloading disabled.
    environment.pop('PYTEST_ADDOPTS', None)
    environment.pop('PYTEST_PLUGINS', None)
    environment['PYTEST_DISABLE_PLUGIN_AUTOLOAD'] = '1'
    environment['VLLM_PLUGINS'] = 'hcu_adapter'
    environment.pop('PYTHONPATH', None)
    environment['PYTHONNOUSERSITE'] = '1'
    if args.tier == 'source':
        environment['HCU_V036_VERIFY_INSTALLED'] = '0'
    if args.tier in {'source', 'portable'}:
        # Empty masks hide devices while retaining Core's deferred-driver
        # Triton imports. '-1' makes recent Core choose placeholder decorators,
        # removing the real JIT metadata that portable source audits inspect.
        environment.update(HCU_ADAPTER_HOST='none', HIP_VISIBLE_DEVICES='',
                           ROCR_VISIBLE_DEVICES='', CUDA_VISIBLE_DEVICES='')
        if args.tier == 'source' and not environment.get('VLLM_TARGET_ROOT'):
            raise ValueError('source tier requires VLLM_TARGET_ROOT')
    if args.tier != 'source':
        environment['HCU_V036_VERIFY_INSTALLED'] = '1'
        # Small CI suites do not need the default compiler sidecar pool. Its
        # interpreter startup can still run Adapter bootstrap during pytest exit.
        environment.setdefault('TORCHINDUCTOR_COMPILE_THREADS', '1')
        # Image must already contain ABI-matched Core, Adapter and vendor wheels.
        # Install only this independent Plugin project, not repository-root setup.py.
        if args.parallel_portable_junit is not None:
            portable_env = environment.copy()
            portable_env.update(HCU_ADAPTER_HOST='none', HIP_VISIBLE_DEVICES='',
                                ROCR_VISIBLE_DEVICES='', CUDA_VISIBLE_DEVICES='')
            portable_env.pop('HCU_DSV4_PEER_SOURCE', None)
        if args.tier in DEVICE_TIERS:
            environment.update(HCU_ADAPTER_HOST='vllm', VLLM_PLUGINS='hcu_adapter',
                           VLLM036_HCU_TEST='1', HCU_VLLM036_RMSNORM_LIVE='1',
                           HCU_VLLM036_GRAPH_LIVE='1', HCU_VLLM036_AITER_INT8_LIVE='1',
                           HCU_SLIMQUANT_LIVE='1')
        installed_version, installed_root = _installed_vllm(environment)
        target = runpy.run_path(str(ROOT / '.github/scripts/hcu_ci/vllm_target.py'))['read_target']()[0]
        if _vllm_release(installed_version)[:2] != _vllm_release(target)[:2]:
            raise ValueError('installed image must provide epoch-zero vLLM ' + target.rsplit('.', 1)[0])
        _install_plugin(environment)
        if args.tier == 'portable':
            environment.pop('HCU_DSV4_PEER_SOURCE', None)
            environment['VLLM_TARGET_ROOT'] = installed_root
            _run_public_selector_cases(environment)
    if args.tier in MULTI_HCU_TESTS:
        return run_multi_hcu(args.tier, environment, args.junit.resolve())
    # A file may contain portable contracts and marked HCU numerics together.
    # Select actual pytest markers rather than inferring hardware from its name.
    markers = {'device': 'hcu and not gfx938', 'device-gfx938': 'hcu and not kv_e5m2',
               'portable': 'not hcu'}
    marker_args = [] if args.tier == 'source' else ['-m', markers.get(args.tier, 'hcu')]
    if args.tier == 'portable':
        return run_portable_tests(files, environment, args.junit.resolve(), args.portable_workers)

    def run_selected():
        if ids:
            return run_device_tests(files, marker_args, environment, args.junit.resolve(), args.tier, ids)
        return run_pytest(files, marker_args, environment, args.junit.resolve(), args.tier)

    if args.parallel_portable_junit is None:
        return run_selected()

    # Install and verify exactly once. The two pytest processes use independent
    # environments and caches. Both must finish even when the first one fails.
    portable_env['VLLM_TARGET_ROOT'] = installed_root
    portable_files = selected_files('portable', portable_env)
    if not portable_files:
        raise ValueError('v0.36 portable suite is empty')

    def run_portable():
        _run_public_selector_cases(portable_env)
        return run_portable_tests(portable_files, portable_env,
                                  args.parallel_portable_junit.resolve(), args.portable_workers)

    with ThreadPoolExecutor(max_workers=2) as pool:
        portable = pool.submit(run_portable)
        device = pool.submit(run_selected)
        codes = [job.result() for job in (device, portable)]
    return next((code for code in codes if code), 0)


# MiniMax must verify the BoltOps installation before its first import.
# Other tests legitimately import BoltOps during collection.
FRESH_IMPORT_TEST = 'tests/vllm036/test_minimax_boltops_fallback_hcu.py'


def _visible_arches():
    import torch
    return [torch.cuda.get_device_properties(i).gcnArchName.split(':', 1)[0]
            for i in range(torch.cuda.device_count())]


def check_multi_hcu(tier, devices):
    count, _ = MULTI_HCU_TESTS[tier]
    allowed = ('gfx936', 'gfx938') if tier == 'w4a8-megamoe-ep8' else ('gfx938',)
    if tier == 'ct-int8-ep8':
        allowed = tuple(QUALIFICATION.values())
    elif tier == 'ct-w4a8-ep8':
        # Source jobs and --list must work without the installed Adapter.
        from hcu_adapter.bridges.vllm_capabilities import AITER_MOE_ARCHES

        allowed = AITER_MOE_ARCHES
    if len(devices) != count or len(set(devices)) != 1 or devices[0] not in allowed:
        raise ValueError(f'{tier} requires {count} identical visible HCUs from {allowed}')


def validate_multi_suite(tier, report, rank=None):
    root = validate_result(report)
    parts = list(root.iter('testsuite'))
    label = tier if rank is None else f'{tier}-rank-{rank}'
    if len(parts) != 1 or (rank is not None and parts[0].get('name') != label):
        raise ValueError(f'{label}: missing or mislabelled suite')
    suite = parts[0]
    module = Path(MULTI_HCU_TESTS[tier][1]).with_suffix('').as_posix().replace('/', '.')
    names = MULTI_HCU_CASES[tier]
    cases = suite.findall('testcase')
    if (cases != list(root.iter('testcase')) or suite.get('tests') != str(len(names))
            or any(suite.get(key) != '0' for key in ('errors', 'failures', 'skipped'))
            or any(c.get('classname') != module for c in cases)
            or sorted(c.get('name', '') for c in cases) != sorted(names)):
        raise ValueError(f'{label}: expected exactly {names} from {module}')
    return suite


def run_multi_hcu(tier, environment, junit):
    """Use only a dedicated allocation. Each torchrun rank owns one report."""
    junit.unlink(missing_ok=True)
    count, path = MULTI_HCU_TESTS[tier]
    check_multi_hcu(tier, _visible_arches())
    if count == 2:
        status = run_pytest([path], ['-m', 'hcu'], environment, junit, tier)
        if not status:
            validate_multi_suite(tier, junit)
        return status
    with tempfile.TemporaryDirectory(dir=junit.parent.resolve()) as reports:
        command = [sys.executable, '-m', 'torch.distributed.run', '--standalone',
                   f'--nproc-per-node={count}', '--no-python', 'bash', '-ec',
                   '"$1" -m pytest -q "$2" --strict-markers -p no:cacheprovider '
                   '-o xfail_strict=true '
                   f'-o junit_suite_name="{tier}-rank-$LOCAL_RANK" '
                   '--junitxml="$3/rank-$LOCAL_RANK.xml"', 'worker',
                   sys.executable, path, reports]
        paths = [Path(reports) / f'rank-{rank}.xml' for rank in range(count)]
        published = False
        try:
            result = subprocess.run(command, cwd=ROOT, env=environment)
            if result.returncode:
                return result.returncode
            suites = ET.Element('testsuites')
            for rank, report in enumerate(paths):
                suites.append(validate_multi_suite(tier, report, rank))
            merged = Path(reports) / 'merged.tmp'
            ET.ElementTree(suites).write(merged, encoding='utf-8', xml_declaration=True)
            merged.replace(junit)
            published = True
        finally:
            # Keep even truncated XML from interrupted ranks, separate from any rerun.
            if not published:
                available = [p for p in paths if p.is_file() and not p.is_symlink()]
                if available:
                    saved = Path(tempfile.mkdtemp(dir=junit.parent, prefix=f'{junit.name}.failed-'))
                    print(f'{tier}: failed rank reports in {saved}', file=sys.stderr)
                    for report in available:
                        report.replace(saved / report.name)
    return 0


def run_pytest(files, marker_args, environment, junit, tier):
    junit.unlink(missing_ok=True)
    if tier in DEVICE_ARCH:
        # Keep fresh collection sidecars private, even when reusing --junit.
        args = [*marker_args, '-p', 'tools.run_v036_ci', '-o', f'junit_suite_name={tier}']
        with tempfile.TemporaryDirectory(dir=junit.parent, prefix=tier + '-') as tmp:
            report = Path(tmp) / 'result.xml'
            try:
                return _run_pytest(files, args, environment, report, tier)
            finally:
                if report.is_file():
                    report.replace(junit)
    return _run_pytest(files, marker_args, environment, junit, tier)


def _run_pytest(files, marker_args, environment, junit, tier):
    groups = [files]
    shard = 'tools.run_v036_ci' in marker_args
    if (tier == 'device' or shard) and FRESH_IMPORT_TEST in files and len(files) > 1:
        groups = [[FRESH_IMPORT_TEST], [f for f in files if f != FRESH_IMPORT_TEST]]
    reports = []
    status = 0
    for index, group in enumerate(groups):
        output = junit if len(groups) == 1 else junit.with_suffix(f'.{index}.xml')
        cache = junit.with_suffix('') / 'pytest' if shard else f'.pytest_cache/v036/{tier}'
        result = subprocess.run([sys.executable, '-m', 'pytest', '-q', *group, *marker_args,
            '--strict-markers', '--junitxml', str(output),
            '-o', 'xfail_strict=true', '-o', f'cache_dir={cache}'],
            cwd=ROOT, env=environment)
        status = status or result.returncode
        reports.append(output)
    if len(reports) > 1:
        suites = ET.Element('testsuites')
        for path in reports:
            root = ET.parse(path).getroot()
            suites.extend([root] if root.tag == 'testsuite' else list(root))
        ET.ElementTree(suites).write(junit, encoding='utf-8', xml_declaration=True)
    if status:
        return status
    for path, group in zip(reports, groups):
        root = validate_result(path)
        if shard:
            _check_device_cases(path, root, group)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
