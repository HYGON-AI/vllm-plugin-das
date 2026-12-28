"""Opt-in gfx936 PA integration checks; no model or performance measurements.

Run only in a fresh process on an explicitly leased device. Required variables:
VLLM_HCU_RUN_PA_DEVICE_TESTS=1, QWEN_PA_TEST_CORE_SHA256,
QWEN_PA_TEST_EXPECTED_PCI and QWEN_PA_TEST_OUTPUT (persistent evidence directory).
The installed wrapper must be this reviewed revision and exact96fe/6cfed FA.
All16 ordinary native/standalone candidates must use the new precision entry
and unchanged independent FP32/product ORACLE1 gates. Six original non-unit
fixtures are explicit saved-Core bitwise/zero-PA fallbacks, not new ABI cases.
The old4735 raw-tail xfail remains separate and uses that exact old library.
Both production-tail regressions must actually submit the new entry through
DAS native/standalone, including high physical pages and changed-input Graph.
"""
from __future__ import annotations

import ctypes
import gc
import hashlib
import inspect
import importlib.util
import json
import math
import os
from pathlib import Path
from types import SimpleNamespace
import random
import traceback

import pytest

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.skipif(os.environ.get("VLLM_HCU_RUN_PA_DEVICE_TESTS") != "1",
                              reason="Requires explicit device lease and operator identity")
LIBRARY_SHA = "6cfed0f531788ac118221708702176260dda4587349fdf12207d2696985d3dac"
NEW_ENTRY = "forward_precise_bf16_residual"
LEGACY_SHA = "4735927f575674dcef6b20b8778f6c6c4a0258289abc4ecc43e9c7f26f4b2815"
STD = .0625
R1_TEST_SHA = "2ac37d9a017294477482bb7c92e958c879d14128ecbc60657c4ae9b6a76a396f"


@pytest.fixture(scope="module")
def runtime():
    from vllm_hcu.ops import qwen_pa_decode as pa
    import flash_attn_2_cuda as native
    from vllm_hcu.v1.attention.backends import fa_utils

    for key, value in [("VLLM_HCU_USE_CUSTOM_OPS", "1"),
                       ("VLLM_HCU_QWEN_PA_DECODE", "1"),
                       ("VLLM_HCU_QWEN_PA_DECODE_AUDIT", "1")]:
        if os.environ.get(key) != value:
            pytest.fail(key + " must be explicitly " + value)
    if os.environ.get("VLLM_HCU_QWEN_PA_DECODE_AUDIT_ORACLE") != "1":
        pytest.fail("R2 ordinary cases require the existing product ORACLE1 policy")
    if os.environ.get("VLLM_HCU_QWEN_PA_DECODE_AUDIT_AFTER"):
        pytest.fail("Unset the delayed-audit marker: every ordinary eager case must be audited")
    core_sha = hashlib.sha256(Path(pa.__file__).read_bytes()).hexdigest()
    if core_sha != os.environ["QWEN_PA_TEST_CORE_SHA256"]:
        pytest.fail("Installed PA wrapper differs from the frozen test source")
    assert torch.cuda.device_count() == 1
    device = torch.device("cuda", 0)
    props = torch.cuda.get_device_properties(device)
    assert props.gcnArchName.startswith("gfx936") and props.name == "BW100"
    pci = ctypes.create_string_buffer(64)
    get_pci = ctypes.CDLL("libamdhip64.so").hipDeviceGetPCIBusId
    get_pci.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
    get_pci.restype = ctypes.c_int
    assert get_pci(pci, 64, 0) == 0
    assert pci.value.decode().lower() == os.environ["QWEN_PA_TEST_EXPECTED_PCI"].lower()
    output = Path(os.environ["QWEN_PA_TEST_OUTPUT"])
    output.mkdir(parents=True, exist_ok=False)  # Never overwrite an earlier device attempt.
    capture = Path(os.environ["VLLM_HCU_QWEN_PA_DECODE_AUDIT_CAPTURE"])
    if not capture.is_absolute() or capture.resolve() == output.resolve() or output.resolve() not in capture.resolve().parents:
        pytest.fail("R2 requires a fresh persistent oracle-evidence subdirectory of QWEN_PA_TEST_OUTPUT")
    capture.mkdir(parents=True, exist_ok=False)
    proof, library = pa.qualified_proof()
    assert proof["library_sha256"] == LIBRARY_SHA
    assert hashlib.sha256(library.read_bytes()).hexdigest() == LIBRARY_SHA
    operator = pa.extension()  # Approved bytes only; this is the actual extension.
    assert callable(operator.forward_precise_bf16_residual)
    original_forward = operator.forward_precise_bf16_residual
    launches = []

    def observed_forward(*args):
        # Observe submission only; delegate unchanged to the approved GPU code.
        launches.append(dict(capturing=torch.cuda.is_current_stream_capturing(),
                             output_pointer=args[0].data_ptr(),callable=NEW_ENTRY))
        return original_forward(*args)

    operator.forward_precise_bf16_residual = observed_forward
    before_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    native_reference = inspect.unwrap(native.paged_attention)
    standalone_reference = inspect.unwrap(fa_utils._run_stride_aware_paged_attention)
    pa.install_interface()
    pa.install_standalone_route(fa_utils)
    assert inspect.unwrap(fa_utils._run_stride_aware_paged_attention) is standalone_reference
    assert pa.prepare_for_device(device) and pa.prepare_for_stream(device)
    assert pa.graph_preparation_allowed(device), "A denied worker owner requires its own fresh test process"
    token = pa._unit_scales.set(True)  # Actual backend unit-scale scope; guards remain real.
    identity = dict(core_sha256=core_sha, library_sha256=LIBRARY_SHA,
                    pci=pci.value.decode(), device=props.name, arch=props.gcnArchName,
                    stride_aware_source=inspect.getsourcefile(standalone_reference),
                    stride_aware_source_sha256=hashlib.sha256(Path(inspect.getsourcefile(standalone_reference)).read_bytes()).hexdigest(),
                    standalone_saved_original_is_wrapper_bottom=True,
                    instrumentation="Submission spy delegates the approved extension unchanged; no guard replacements",
                    protocol="PA16_original_R2_numeric;nonunit6_saved_Core_bitwise;tail2_actual_DAS_newentry",
                    r1_test_sha256=R1_TEST_SHA, original_r1_oracle0_failure_preserved=True,
                    numerical_gate="All16 PA FP32 complete-head relL2<.02 and atol.002/rtol.03 unchanged; nonunit fallback Core bitwise with errors recorded",
                    product_gate="Global native RMS<=.02; native proximity OR existing selected-head FP64 pointwise and L2<=native+1e-12",
                    oracle_evidence_directory=str(capture),
                    ordinary_stds=[STD, 1., 2.], performance_measured=False)
    (output / "identity.json").write_text(json.dumps(identity, indent=2) + "\n")
    yield dict(pa=pa, native=native, fa_utils=fa_utils, raw=native_reference,
               fallback=standalone_reference, device=device, output=output, operator=operator,
               launches=launches)
    operator.forward_precise_bf16_residual = original_forward
    pa._unit_scales.reset(token)
    torch.cuda.synchronize(device)
    torch.backends.cuda.matmul.allow_tf32 = before_tf32


class Pages:
    def __init__(self, lengths, rank, interleaved, large=False, std=STD):
        self.initial = list(lengths)
        self.upper = max(1, max(lengths))
        self.columns = math.ceil(self.upper / 64)
        self.batch, self.rank = len(lengths), rank
        self.pool = 32769 if large else max(64, self.columns + 7)
        self.interleaved, self.large = interleaved, large
        self.std = std
        if interleaved:
            self.storage = torch.empty((self.pool, 65536), dtype=torch.float8_e5m2, device="cuda")
            self.k = self.storage.as_strided((self.pool, 2, 64, 256), (65536, 16384, 256, 1))
            self.v = self.storage.as_strided(self.k.shape, self.k.stride(), 32768)
        else:
            self.storage = None
            self.k = torch.empty((self.pool, 2, 64, 256), dtype=torch.float8_e5m2, device="cuda")
            self.v = torch.empty_like(self.k)
        assert self.k.stride()[1:] == self.v.stride()[1:] == (16384, 256, 1)
        if large:
            assert interleaved and self.k.numel() < 2**31
            assert (1 + sum((n-1)*s for n, s in zip(self.k.shape, self.k.stride()))) == 2147516416
        self.q_storage = torch.empty((self.batch, 2, 16, 256), dtype=torch.bfloat16, device="cuda")
        self.q = self.q_storage[:, :1]
        self.table = torch.empty((self.batch, self.columns), dtype=torch.int32, device="cuda")
        self.lengths = torch.empty(self.batch, dtype=torch.int32, device="cuda")
        shape = (self.batch, 1, 16, 256) if rank == 4 else (self.batch, 16, 256)
        self.out = torch.full(shape, 9., dtype=torch.bfloat16, device="cuda")
        self.refresh(20261216)

    def refresh(self, seed, changed_lengths=False):
        self.seed = seed
        lengths = ([1 if n == 0 else (0 if row % 3 == 0 else max(1, n-1))
                    for row, n in enumerate(self.initial)]
                   if changed_lengths else self.initial)
        assert all(0 <= n <= self.upper for n in lengths)
        self.host_lengths = lengths
        randomizer = random.Random(seed)
        table = []
        for length in lengths:
            live = randomizer.sample(range(self.pool), math.ceil(length / 64))
            table.append(live + [0] * (self.columns-len(live)))
        if self.large:
            row = next(i for i, n in enumerate(lengths) if n > 0)
            # Keep actual high physical IDs live, not merely a large allocation.
            live_count = math.ceil(lengths[row] / 64)
            if self.pool-1 in table[row][:live_count]:
                position = table[row].index(self.pool-1)
                table[row][position], table[row][0] = table[row][0], table[row][position]
            else:
                table[row][0] = self.pool-1
            assert table[row][0] * 65536 >= 2**31
        self.table.copy_(torch.tensor(table, dtype=torch.int32, device="cuda"))
        self.lengths.copy_(torch.tensor(lengths, dtype=torch.int32, device="cuda"))
        assert self.table.is_contiguous()
        self.host_table = table
        ids = sorted({page for row, n in zip(table, lengths) for page in row[:math.ceil(n/64)]})
        self.live_ids = torch.tensor(ids, dtype=torch.int64, device="cuda")
        generator = torch.Generator(device="cuda").manual_seed(seed)
        self.q_storage.normal_(std=self.std, generator=generator)
        if self.storage is not None:
            self.storage.view(torch.uint8).fill_(0x7f)
            if ids:
                packed = (torch.randn((len(ids), 65536), dtype=torch.bfloat16, device="cuda", generator=generator)*self.std).to(torch.float8_e5m2)
                self.storage.view(torch.uint8).index_copy_(0, self.live_ids, packed.view(torch.uint8))
        else:
            for tensor in (self.k, self.v):
                tensor.view(torch.uint8).fill_(0x7f)
                if ids:
                    packed = (torch.randn((len(ids), 2, 64, 256), dtype=torch.bfloat16, device="cuda", generator=generator)*self.std).to(torch.float8_e5m2)
                    tensor.view(torch.uint8).index_copy_(0, self.live_ids, packed.view(torch.uint8))

    def native_args(self, out=None):
        return (self.out if out is None else out, self.q, self.k, self.v, .0625,
                self.table, self.lengths, None, "", None, None, None,
                self.upper, None, 1, -1, -1, True)

    def arguments(self, scales):
        return dict(q=self.q[:, 0], k=self.k, v=self.v, out=self.out,
                    cu_seqlens_q=torch.arange(self.batch+1, dtype=torch.int32, device="cuda"),
                    block_table=self.table, seqused_k=self.lengths, max_seqlen_q=1,
                    max_seqlen_k=self.upper, layout="bhsd", causal=True,
                    softmax_scale=.0625, k_descale=scales[0], v_descale=scales[1])

    def oracle(self, candidate, reference, scales=(None, None), final_zero=False,
               require_candidate_numeric=True):
        if not require_candidate_numeric:
            # A deliberately retained original route is qualified by exact
            # equivalence, not by claiming it repairs Core's inherited error.
            assert torch.equal(candidate.view(torch.int16), reference.view(torch.int16)), \
                "Retained Core output differs from its saved original"
        results = []
        for row, length in enumerate(self.host_lengths):
            if length == 0:
                if final_zero:
                    assert bool((candidate[row] == 0).all())
                continue
            pages = self.table[row, :math.ceil(length/64)].long()
            tensors, unscaled = [], []
            for cache, descale in zip((self.k, self.v), scales):
                logical = cache.view(torch.uint8).index_select(0, pages).view(torch.float8_e5m2).float()
                logical = logical.permute(1, 0, 2, 3).reshape(2, -1, 256)[:, :length]
                unscaled.append(logical)
                if descale is not None:
                    logical = logical * descale.float().reshape(())
                tensors.append(logical)
            keys, values = tensors
            scores = torch.matmul(self.q[row, 0].float().reshape(2, 8, 256), keys.transpose(-1, -2))*.0625
            truth = torch.matmul(scores.softmax(-1), values).reshape(16, 256)
            for name, output in (("candidate", candidate), ("reference", reference)):
                actual = output.reshape(self.batch, 16, 256)[row].float()
                assert bool(torch.isfinite(actual).all()), name + " contains nonfinite positive outputs"
                relative = (actual-truth).norm(dim=-1)/truth.norm(dim=-1).clamp_min(1e-12)
                close = torch.isclose(actual, truth, atol=.002, rtol=.03).all(dim=-1)
                label = name if require_candidate_numeric else (
                    "retained_Core" if name == "candidate" else "saved_original_Core")
                record = dict(row=row, source=label, max_head_relative_l2=float(relative.max()),
                                    max_relative_l2_head=int(relative.argmax()),
                                    per_head_relative_l2=relative.detach().cpu().tolist(),
                                    per_head_l2=(actual-truth).norm(dim=-1).detach().cpu().tolist(),
                                    per_head_pointwise_passed=close.detach().cpu().tolist(),
                                    per_head_max_abs=(actual-truth).abs().amax(dim=-1).detach().cpu().tolist(),
                                    independent_numeric_gate_required=name == "candidate" and require_candidate_numeric,
                                    max_abs=float((actual-truth).abs().max()),
                                    max_abs_head=int((actual-truth).abs().argmax())//256,
                                    max_abs_channel=int((actual-truth).abs().argmax())%256)
                if name == "candidate" and not require_candidate_numeric:
                    # Record independent FP64 errors only for complete Core
                    # heads failing FP32 pointwise. These diagnostics never
                    # turn a failed PA numerical gate into a pass.
                    diagnostics = []
                    for head in (~close).nonzero().flatten().cpu().tolist():
                        key, value = [tensor[head//8].cpu().double() for tensor in unscaled]
                        for tensor, descale in zip((key, value), scales):
                            if descale is not None:
                                tensor.mul_(descale.detach().cpu().double().reshape(()))
                        query = self.q[row, 0, head].cpu().double()
                        fp64 = ((key @ query) * .0625).softmax(0) @ value
                        core = actual[head].cpu().double()
                        margin = (core-fp64).abs() - .002 - .03*fp64.abs()
                        channel = int(margin.argmax())
                        diagnostics.append(dict(head=head,pointwise_fp64=bool(torch.isclose(core,fp64,atol=.002,rtol=.03).all()),
                            relative_l2_fp64=float((core-fp64).norm()/fp64.norm().clamp_min(1e-12)),
                            worst_margin_channel=channel,max_margin=float(margin.max()),
                            observed=float(core[channel]),fp64=float(fp64[channel])))
                    record.update(original_Core_bitwise_equal=True,fp64_diagnostics=diagnostics,
                        fp64_coverage="Only complete heads failing FP32 pointwise; diagnostic, not qualification")
                results.append(record)
                if name == "candidate" and require_candidate_numeric:
                    assert bool((relative < .02).all()) and bool(close.all()), (name, row, results[-1])
        return results

    def failure_sample(self, path):
        torch.save(dict(seed=self.seed, std=self.std, q=self.q.cpu(), lengths=self.host_lengths,
                        table=self.host_table, k_stride=self.k.stride(), v_stride=self.v.stride(),
                        physical_ids=self.live_ids.cpu(),
                        k_bytes=self.k.view(torch.uint8).index_select(0, self.live_ids).cpu(),
                        v_bytes=self.v.view(torch.uint8).index_select(0, self.live_ids).cpu(),
                        output=self.out.cpu()), path)


def exercise(runtime, pages, name, standalone, scales=(None, None), expect_pa=True):
    pa, device = runtime["pa"], runtime["device"]
    parameters = pages.arguments(scales) if standalone else None
    report = dict(kind="ordinary_numeric", protocol="R2_product_ORACLE1_plus_candidate_FP32",
                  name=name, batch=pages.batch, lengths=pages.initial, rank=pages.rank,
                  interleaved=pages.interleaved, pool=pages.pool, k_stride=list(pages.k.stride()),
                  high_physical_id=pages.pool-1 if pages.large else None,
                  std=pages.std, graph_changes=[], qualified=False, performance_measured=False)
    keep = pa.snapshot_prepared_streams(device)
    graph = None
    first_launch = len(runtime["launches"])
    first_oracle = pa._oracle_calls
    standalone_pa_selected = standalone and expect_pa and pa._standalone_precision_qualified(device)
    require_candidate_numeric = not standalone or standalone_pa_selected
    if not require_candidate_numeric:
        report.update(kind="original_Core_equivalence",protocol="Retain saved Core bitwise; record independent FP32/FP64 errors",
                      PA_numeric_qualification=False)

    def call():
        if standalone:
            assert pa._standalone_route_supported(parameters) is expect_pa, "Real standalone unit-scale guard disagrees with fixture"
            assert runtime["fa_utils"]._run_stride_aware_paged_attention(parameters) is pages.out
        else:
            assert pa._native_supported(pages.native_args()), "Real native guard rejected fixture"
            assert runtime["native"].paged_attention(*pages.native_args()) is None

    def reference(before):
        expected = torch.full_like(before, float("nan"))
        if standalone:
            runtime["fallback"](dict(parameters, out=expected))
            if standalone_pa_selected:
                expected.masked_fill_(pages.lengths[:, None, None] == 0, 0.)
        else:
            positive = (pages.lengths > 0).reshape((-1,) + (1,)*(before.ndim-1))
            expected = torch.where(positive, expected, before)
            runtime["raw"](*pages.native_args(expected))
        return expected

    def check_zero(before):
        if not standalone:
            zero = pages.lengths == 0
            assert torch.equal(pages.out[zero], before[zero]), "Raw zero-context ABI must preserve caller storage"

    def replay_product_audit(expected):
        # Outside capture, preserve every existing product gate on replayed
        # results too. The independent candidate FP32 gate remains additional.
        if standalone:
            if not standalone_pa_selected:
                return  # Production preserves Core without invoking PA audit.
            arguments = (pages.out.unsqueeze(1), pages.q, pages.k, pages.v, .0625,
                         pages.table, pages.lengths, None, "", None, scales[0], scales[1],
                         pages.upper, None, 1, -1, -1, True)
            pa._audit_outputs(arguments, expected, pages.out, final_zero=True, oracle_args=arguments)
        else:
            pa._audit_outputs(pages.native_args(), expected, pages.out)

    try:
        with torch.inference_mode():
            before = pages.out.clone()
            call()  # Actual eager audit must pass before any capture.
            check_zero(before)
            expected = reference(before)
            report["eager"] = pages.oracle(pages.out, expected, scales, standalone,
                                            require_candidate_numeric=require_candidate_numeric)
            report["eager_saved_Core_bitwise_equal"] = True if not require_candidate_numeric else None
            main_stream = torch.cuda.current_stream(device)
            capture_stream = torch.cuda.Stream(device=device)
            capture_stream.wait_stream(main_stream)
            with torch.cuda.stream(capture_stream):
                assert pa.prepare_for_stream(device)
                call()  # Warm kernels and selection logging on this actual stream.
            capture_stream.synchronize()
            main_stream.wait_stream(capture_stream)
            graph = torch.cuda.CUDAGraph()
            capture_stream.wait_stream(main_stream)
            with torch.cuda.graph(graph, stream=capture_stream):
                call()  # audit is disabled by the real capture-state predicate.
            for index, changed in enumerate((False, True, False)):
                pages.refresh(20261316+index, changed_lengths=changed)
                before = pages.out.clone()
                graph.replay()
                torch.cuda.synchronize(device)
                check_zero(before)
                expected = reference(before)
                replay_product_audit(expected)
                metrics = pages.oracle(pages.out, expected, scales, standalone,
                                       require_candidate_numeric=require_candidate_numeric)
                report["graph_changes"].append(dict(seed=pages.seed, lengths=pages.host_lengths,
                    inputs_lengths_and_table_modified=True, checks=metrics,
                    saved_Core_bitwise_equal=True if not require_candidate_numeric else None))
            submissions = runtime["launches"][first_launch:]
            if standalone and not standalone_pa_selected:
                assert not submissions, "A declined non-unit call replaced original Core standalone attention"
            else:
                assert all(item["callable"] == NEW_ENTRY for item in submissions)
                assert any(item["capturing"] for item in submissions), "No approved candidate was submitted to the graph"
                assert any(not item["capturing"] for item in submissions), "No approved eager candidate executed"
            report.update(qualified=True, graph_actual_stream=int(capture_stream.cuda_stream),
                          actual_extension_submissions=submissions,
                          reference_positive_rows_poisoned=True, native_zero_preservation_checked=not standalone,
                          standalone_reference_zero_finalized=standalone,
                          production_oracle1_call_interval=[first_oracle, pa._oracle_calls],
                          actual_route="Core_stride_aware_fallback" if standalone and not standalone_pa_selected else "PA512",
                          PA512_selected=not standalone or standalone_pa_selected,
                          existing_product_gates_preserved=True if require_candidate_numeric else None,
                          candidate_fp32_gates_unchanged=True if require_candidate_numeric else None,
                          PA_numeric_gate_applied=require_candidate_numeric,
                          reference_error_is_recorded_not_used_as_mathematical_truth=True)
    except BaseException:
        report["failure"] = traceback.format_exc()
        try:
            pages.failure_sample(runtime["output"]/(name+"_failed_sample.pt"))
        except BaseException as error:
            report["sample_save_error"] = repr(error)
        raise
    finally:
        (runtime["output"]/(name+".json")).write_text(json.dumps(report, indent=2)+"\n")
        del graph
        gc.collect()
        # This fresh, model-free process owns these temporary test graphs only.
        pa.release_profile_workspaces(device, keep)


@pytest.mark.parametrize("lengths,rank", [
    ([511], 3), ([0, 512], 4), (([0, 7, 511, 512, 513]*7)[:32], 3),
    ([40960]*64, 4), ([0, 0], 3), ([0, 0], 4),
])
def test_real_native_eager_and_graph(runtime, lengths, rank):
    exercise(runtime, Pages(lengths, rank, False), "native_b%d_k%d_r%d_std%g" % (len(lengths), max(lengths), rank, STD), False)


def host_backend_scope(runtime, tensors, host_values, action):
    """Exercise the real backend scope from explicit host unit/nonunit metadata."""
    def forward(self,layer):return action()
    module=SimpleNamespace(FlashAttentionImpl=type("FixtureImpl",(),{"forward":forward}))
    runtime["pa"].install_backend(module)
    layer=SimpleNamespace(_k_scale_float=host_values[0],_v_scale_float=host_values[1],
                          _k_scale=tensors[0],_v_scale=tensors[1])
    return module.FlashAttentionImpl().forward(layer)


@pytest.mark.parametrize("lengths,shape,scales,large", [
    ([513], (), (1., 1.), False), ([0, 511], (1,), (1., 1.), False),
    (([0, 512, 513, 40960]*8), (1, 1, 1, 1), (1., 1.), False),
    ([512]*64, (1,), (1., 1.), False), ([0, 0], (), (1., 1.), False),
    ([7, 513]*16, (1,), (1., 1.), True),
])
def test_real_standalone_final_semantics_without_raw_native(runtime, monkeypatch, lengths, shape, scales, large):
    def forbidden(*a, **k):
        pytest.fail("Standalone reference/candidate reached raw native PA")
    monkeypatch.setattr(runtime["native"], "paged_attention", forbidden)
    descales = tuple(torch.full(shape, value, dtype=torch.float32, device="cuda") for value in scales)
    def run():
        exercise(runtime, Pages(lengths, 3, True, large),
                 "standalone_b%d_k%d_large%d_std%g" % (len(lengths), max(lengths), large, STD), True, descales)
    host_backend_scope(runtime, descales, (1.,1.), run)


@pytest.mark.parametrize("lengths,shape,scales,large", [
    ([513], (), (.5, .5), False), ([0, 511], (1,), (.5, .5), False),
    (([0, 512, 513, 40960]*8), (1, 1, 1, 1), (.5, .5), False),
    ([512]*64, (1,), (.7, 1.3), False), ([0, 0], (), (.5, .5), False),
    ([7, 513]*16, (1,), (.5, .5), True),
])
def test_nonunit_standalone_retains_saved_Core_without_PA(runtime, monkeypatch, lengths, shape, scales, large):
    def forbidden(*a, **k):
        pytest.fail("Standalone reference/candidate reached raw native PA")
    monkeypatch.setattr(runtime["native"], "paged_attention", forbidden)
    descales = tuple(torch.full(shape, value, dtype=torch.float32, device="cuda") for value in scales)
    def run():
        exercise(runtime, Pages(lengths, 3, True, large),
                 "nonunit_standalone_b%d_k%d_large%d_std%g" % (len(lengths), max(lengths), large, STD),
                 True, descales, expect_pa=False)
    host_backend_scope(runtime, descales, scales, run)


@pytest.mark.parametrize("std", [1., 2.])
@pytest.mark.parametrize("standalone", [False, True])
def test_unit_scale_b32_norm_sized_distributions(runtime, monkeypatch, std, standalone):
    if standalone:
        def forbidden(*a, **k):
            pytest.fail("Std1/std2 standalone reached raw native PA")
        monkeypatch.setattr(runtime["native"], "paged_attention", forbidden)
    lengths = [511, 512, 513, 1024]*8
    pages = Pages(lengths, 3 if standalone else 4, standalone, std=std)
    name = "%s_b32_boundaries_std%g" % ("standalone" if standalone else "native", std)
    exercise(runtime, pages, name, standalone)


def test_strict_oracle0_std2_rejects_without_publishing(runtime, monkeypatch):
    """Retain the old policy rejection separately from R2 numeric qualification."""
    pa = runtime["pa"]
    pages = Pages([511, 512, 513, 1024]*8, 4, False, std=2.)
    folder = runtime["output"] / "strict_oracle0_evidence"
    folder.mkdir(exist_ok=False)
    monkeypatch.setenv("VLLM_HCU_QWEN_PA_DECODE_AUDIT_ORACLE", "0")
    monkeypatch.setenv("VLLM_HCU_QWEN_PA_DECODE_AUDIT_CAPTURE", str(folder))
    before_calls = pa._oracle_calls
    first_launch = len(runtime["launches"])
    report = dict(kind="strict_oracle0_expected_rejection", diagnostic_only=True,
                  qualified=False, numeric_qualification=False, policy_regression_passed=False,
                  r1_test_sha256=R1_TEST_SHA, original_r1_failure_preserved=True,
                  seed=pages.seed, std=pages.std, lengths=pages.initial,
                  protocol="Original ORACLE0 global RMS/native allclose gate, no FP64 substitution")
    try:
        assert pa._native_supported(pages.native_args())
        with torch.inference_mode(), pytest.raises(pa.PAAuditError, match="PA512 output mismatch") as caught:
            runtime["native"].paged_attention(*pages.native_args())
        torch.cuda.synchronize(runtime["device"])
        reported_rms = float(str(caught.value).rsplit("rms=", 1)[1])
        assert 0 <= reported_rms <= .02, "Do not misclassify a new RMS regression as the expected strict proximity rejection"
        assert bool((pages.out == 9).all()), "Expected rejection must not publish candidate/reference output"
        assert pa._oracle_calls == before_calls, "ORACLE0 must not perform FP64 adjudication"
        assert len(runtime["launches"]) == first_launch + 1, "The approved candidate must actually execute once"
        report.update(policy_regression_passed=True, rejection=str(caught.value),
                      original_outer_rms_gate_passed=True, observed_rms=reported_rms,
                      caller_output_still_sentinel9=True, fp64_oracle_calls_unchanged=True,
                      evidence_directory=str(folder))
    finally:
        (runtime["output"] / "strict_oracle0_std2_expected_rejection.json").write_text(json.dumps(report, indent=2)+"\n")


def test_inherited_tiny_probability_tail_is_an_explicit_diagnostic(runtime):
    pages = Pages([512], 4, False)
    pages.q_storage.zero_()
    pages.q[..., 0] = 16
    keys = torch.zeros(pages.k.shape, dtype=torch.bfloat16, device="cuda")
    values = torch.full_like(keys, 57344)
    first = pages.host_table[0][0]
    keys[first, :, 0, 0] = 20
    values[first, :, 0, :] = 0
    pages.k.view(torch.uint8).copy_(keys.to(torch.float8_e5m2).view(torch.uint8))
    pages.v.view(torch.uint8).copy_(values.to(torch.float8_e5m2).view(torch.uint8))
    assert runtime["pa"].prepare_for_stream(runtime["device"])
    _, workspace = runtime["pa"]._candidate_resources(runtime["device"])
    # Load the exact old artifact only for its preserved diagnostic; it is
    # never returned by the current production qualifier or prepared cache.
    manifest=Path(os.environ["QWEN_PA_TEST_LEGACY_MANIFEST"])
    proof=json.loads(manifest.read_text());library=manifest.parent/proof["library"]
    assert proof["fa_commit"]=="f68c1a8dd163701a729d4c4adaeb2d552b7c5b6b"
    assert proof["library_sha256"]==LEGACY_SHA and hashlib.sha256(library.read_bytes()).hexdigest()==LEGACY_SHA
    spec=importlib.util.spec_from_file_location("legacy_tail_diagnostic.qwen36_pa_decode_probe",library)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    module.forward_precise_fp32_partial(pages.out, pages.q, pages.k, pages.v,
        pages.table, pages.lengths, 512, 512, workspace)
    torch.cuda.synchronize()
    expected = 511*math.exp(-20)/(1+511*math.exp(-20))*57344
    actual = float(pages.out[0, 0, 0, 0])
    record = dict(kind="known_kernel_limit_diagnostic", diagnostic_only=True, qualified=False, kernel_fix_claimed=False,
                  library_sha256=LEGACY_SHA, source_commit=proof["fa_commit"], function="forward_precise_fp32_partial",
                  library_path=str(library), qualified_DAS_library_sha256=LIBRARY_SHA,
                  qualified_DAS_entry=NEW_ENTRY, expected_fp32=expected, observed=actual,
                  scope="Inherited FP16 P underflow; excluded from ordinary small-std qualification")
    (runtime["output"]/"known_tiny_tail_diagnostic.json").write_text(json.dumps(record, indent=2)+"\n")
    assert bool((pages.out == 0).all()) and expected > .05, "Unexpected change to the frozen known boundary"
    pytest.xfail("Known approved-kernel FP16 probability underflow; wrapper repair does not fix its math")


@pytest.mark.parametrize("large", [False, True])
def test_actual_DAS_new_entry_preserves_tail_at_both_interfaces(runtime, monkeypatch, large):
    """Require real new-entry submission, with no original/Core tail waiver."""
    pa, fa_utils = runtime["pa"], runtime["fa_utils"]
    monkeypatch.setenv("VLLM_HCU_QWEN_PA_DECODE_AUDIT", "0")
    monkeypatch.setenv("VLLM_HCU_QWEN_PA_DECODE_AUDIT_ORACLE", "0")
    standalone = large
    pages = Pages([0,512] if large else [512], 3 if standalone else 4, large, large)
    parameters = pages.arguments((None,None)) if standalone else None
    first_launch = len(runtime["launches"])
    if standalone:
        monkeypatch.setattr(fa_utils,"_run_stride_aware_paged_attention",runtime["fallback"])
        pa.install_standalone_route(fa_utils)
        assert pa._standalone_precision_qualified(runtime["device"])
    else:
        monkeypatch.setattr(runtime["native"],"paged_attention",runtime["raw"])
        pa.install_interface()
    def forbidden_vendor(**kwargs):pytest.fail("High physical pages reached an unsafe vendor path")
    def call():
        if standalone:
            assert pa._standalone_route_supported(parameters)
            assert fa_utils.run_paged_attention(forbidden_vendor,parameters) is pages.out
        else:
            assert pa._native_supported(pages.native_args())
            assert runtime["native"].paged_attention(*pages.native_args()) is None
    def write_tail(score):
        pages.q_storage.zero_();pages.q[...,0]=16
        live=pages.live_ids.cpu().tolist()
        keys=torch.zeros((len(live),2,64,256),dtype=torch.bfloat16,device="cuda")
        values=torch.full_like(keys,57344)
        for row,length in enumerate(pages.host_lengths):
            if length:
                slot=live.index(pages.host_table[row][0]);keys[slot,:,0,0]=score;values[slot,:,0,:]=0
        pages.k.view(torch.uint8).index_copy_(0,pages.live_ids,keys.to(torch.float8_e5m2).view(torch.uint8))
        pages.v.view(torch.uint8).index_copy_(0,pages.live_ids,values.to(torch.float8_e5m2).view(torch.uint8))
    def check(score):
        expected=511*math.exp(-score)/(1+511*math.exp(-score))*57344
        rows=[]
        for row,length in enumerate(pages.host_lengths):
            actual=pages.out[row].float();assert bool(torch.isfinite(actual).all())
            if length==0:
                assert bool((actual==0).all());continue
            truth=torch.full_like(actual,expected)
            relative=(actual-truth).norm(dim=-1)/truth.norm(dim=-1)
            assert bool(torch.isclose(actual,truth,atol=.002,rtol=.03).all())
            assert bool((relative<.02).all())
            assert bool(torch.isclose(actual,truth,atol=0,rtol=.005).all())
            rows.append(dict(row=row,score=score,fp64_analytic_truth=expected,
                             observed=float(actual.reshape(-1)[0]),max_head_relative_l2=float(relative.max())))
        return rows
    graph=None;keep=pa.snapshot_prepared_streams(runtime["device"])
    report=dict(kind="production_tail_route",large=large,qualified=False,kernel_fix_claimed=True,
                expected_route="PA512_new_precision",entry=NEW_ENTRY,
                interface="standalone" if standalone else "native",library_sha256=LIBRARY_SHA,
                graph_replays=[],strict_tail_rtol=.005,strict_tail_atol=0)
    try:
        with torch.inference_mode():
            write_tail(20);pages.out.fill_(float("nan"));call();torch.cuda.synchronize()
            report["eager"]=check(20)
            stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                assert pa.prepare_for_stream(runtime["device"]);call()
            stream.synchronize();graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph,stream=stream):call()
            for score in (20,16,20):
                write_tail(score);pages.out.fill_(float("nan"));graph.replay();torch.cuda.synchronize()
                report["graph_replays"].append(check(score))
            submissions=runtime["launches"][first_launch:]
            assert any(x["capturing"] for x in submissions) and any(not x["capturing"] for x in submissions)
            assert all(x["callable"]==NEW_ENTRY for x in submissions)
            report.update(qualified=True,PA512_submissions=len(submissions),actual_submissions=submissions,
                          high_physical_id=pages.pool-1 if large else None,
                          high_physical_byte_offset=(pages.pool-1)*pages.k.stride(0) if large else None)
    finally:
        (runtime["output"]/("production_tail_route_large%d.json"%large)).write_text(json.dumps(report,indent=2)+"\n")
        del graph;gc.collect();pa.release_profile_workspaces(runtime["device"],keep)
