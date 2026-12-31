# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Native ByteLevel stream checks; no model, Torch or device imports."""
from types import SimpleNamespace

import pytest
from tokenizers import Tokenizer, decoders, models, pre_tokenizers

from hcu_vllm_das.hy4_detokenizer import choose_prompt_tail, install


def tokenizer():
    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    result = Tokenizer(models.BPE({c: i for i, c in enumerate(alphabet)}, []))
    result.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    result.decoder = decoders.ByteLevel()
    return result


def test_three_byte_boundary_has_bounded_work():
    t = tokenizer()
    ids = t.encode('汉' * 28333).ids
    tail = choose_prompt_tail(t, ids, True)
    assert len(tail) == 33
    assert t.decode(tail) == '汉' * 11


@pytest.mark.parametrize('text', ['汉', 'abc', '😀', 'a汉😀', '\ufffd'])
def test_native_stream_continuations_match_complete_prompt(text):
    t = tokenizer()
    ids = t.encode(text * 80).ids
    shortened = decoders.DecodeStream(ids=choose_prompt_tail(t, ids, True))
    original = decoders.DecodeStream(ids=ids)
    for token in t.encode('汉文🙂 x').ids:
        assert shortened.step(t, token) == original.step(t, token)


@pytest.mark.parametrize('skip_special_tokens', [True, False])
def test_clean_short_suffix_after_replacement(skip_special_tokens):
    t = tokenizer()
    t.add_special_tokens(['<end>'])
    ids = t.encode('x' * 120 + '\ufffdabcd').ids
    tail = choose_prompt_tail(t, ids, skip_special_tokens)
    assert tail == ids[-4:]
    original = decoders.DecodeStream(ids=ids, skip_special_tokens=skip_special_tokens)
    shortened = decoders.DecodeStream(ids=tail, skip_special_tokens=skip_special_tokens)
    for token in t.encode('汉😀 <end> abc').ids:
        assert shortened.step(t, token) == original.step(t, token)


@pytest.mark.parametrize('suffix', ['x', 'ab', '汉'])
def test_short_clean_tail_after_replacement_run(suffix):
    t = tokenizer()
    ids = t.encode('\ufffd' * 40 + suffix).ids
    assert choose_prompt_tail(t, ids, True) is ids
    tail = choose_prompt_tail(t, ids, True, dsv4_decode=True)
    assert tail == t.encode(suffix).ids
    original = decoders.DecodeStream(ids=ids)
    shortened = decoders.DecodeStream(ids=tail)
    for token in t.encode('\ufffd' * 8 + '汉🙂 end').ids:
        assert shortened.step(t, token) == original.step(t, token)


def test_budget_and_fallback_keep_original_identity():
    class AlwaysReplacement:
        decoder = decoders.ByteLevel()
        def __init__(self):
            self.sizes = []
        def decode(self, ids, **kwargs):
            self.sizes.append(len(ids))
            return '\ufffd'
    t = AlwaysReplacement()
    ids = [0] * 85000
    assert choose_prompt_tail(t, ids, True) is ids
    assert len(t.sizes) == 12 and sum(t.sizes) == 418
    t.sizes.clear()
    assert choose_prompt_tail(t, ids, True, dsv4_decode=True) is ids
    assert len(t.sizes) == 15 and sum(t.sizes) == 424


@pytest.mark.parametrize("decode", [False, True])
def test_short_tail_requires_explicit_dsv4_decode(monkeypatch, decode):
    from hcu_adapter.extensions import ExtensionContext, ExtensionCommitError
    from hcu_vllm_das import hy4_frontend as frontend

    class Detokenizer:
        def __init__(self, tokenizer, request):
            self.tokenizer = tokenizer
            self.skip_special_tokens = True
            self.stream = decoders.DecodeStream(ids=request.prompt_token_ids)
            self.original = self.stream

    module = SimpleNamespace(FastIncrementalDetokenizer=Detokenizer)
    monkeypatch.setenv("VLLM_HCU_ENABLE_BYTELEVEL_DETOKENIZER_TAIL", "1")
    monkeypatch.setattr(frontend, "_state", None)
    monkeypatch.setattr(frontend, "import_module", lambda _: module)

    def context(enabled):
        names = {"das_hcu_hy4_frontend"}
        if enabled:
            names.add("das_hcu_dsv4_decode")
        return ExtensionContext("0.5.22", "0.33.0", requested_extensions=names)

    frontend.activate(context(decode))
    tok = tokenizer()
    ids = tok.encode("\ufffd" * 40 + "ab").ids
    result = Detokenizer(tok, SimpleNamespace(prompt_token_ids=ids))
    assert (result.stream is not result.original) == decode
    with pytest.raises(ExtensionCommitError, match="scope changed"):
        frontend.activate(context(not decode))


def test_constructor_is_idempotent_and_does_not_mutate_request():
    t = tokenizer()
    class Detokenizer:
        def __init__(self, tokenizer, request):
            self.tokenizer = tokenizer._tokenizer
            self.skip_special_tokens = True
            self.stream = decoders.DecodeStream(ids=request.prompt_token_ids)
    module = SimpleNamespace(FastIncrementalDetokenizer=Detokenizer)
    original = Detokenizer.__init__
    assert install(module)
    wrapper = Detokenizer.__init__
    assert not install(module)
    assert Detokenizer.__init__ is wrapper and wrapper is not original
    ids = t.encode('汉' * 100).ids
    request = SimpleNamespace(prompt_token_ids=ids)
    result = Detokenizer(SimpleNamespace(_tokenizer=t), request)
    assert request.prompt_token_ids is ids
    reference = decoders.DecodeStream(ids=ids)
    for token in t.encode('next 汉').ids:
        assert result.stream.step(t, token) == reference.step(t, token)


def test_replaced_stream_is_not_overwritten():
    class ForeignStream:
        pass
    class Detokenizer:
        def __init__(self, tokenizer, request):
            self.tokenizer = tokenizer._tokenizer
            self.skip_special_tokens = True
            self.stream = ForeignStream()
    module = SimpleNamespace(FastIncrementalDetokenizer=Detokenizer)
    install(module)
    result = Detokenizer(SimpleNamespace(_tokenizer=tokenizer()), SimpleNamespace(prompt_token_ids=[1] * 100))
    assert type(result.stream) is ForeignStream


def test_extension_default_off_does_not_import_core(monkeypatch):
    import importlib
    from hcu_adapter.extensions import ExtensionContext
    extension = importlib.reload(importlib.import_module('hcu_vllm_das.hy4_frontend'))
    monkeypatch.delenv('VLLM_HCU_ENABLE_BYTELEVEL_DETOKENIZER_TAIL', raising=False)
    monkeypatch.setattr(extension, 'import_module', lambda name: pytest.fail(name))
    extension.activate(ExtensionContext('0.5.22', '0.33.0'))
    extension.check_health()


def test_extension_rejects_invalid_flag_before_publication(monkeypatch):
    import importlib
    from hcu_adapter.extensions import ExtensionContext
    extension = importlib.reload(importlib.import_module('hcu_vllm_das.hy4_frontend'))
    monkeypatch.setenv('VLLM_HCU_ENABLE_BYTELEVEL_DETOKENIZER_TAIL', 'typo')
    with pytest.raises(ValueError, match='0 or 1'):
        extension.activate(ExtensionContext('0.5.22', '0.33.0'))


def test_required_capability_cannot_pass_with_disabled_provider(monkeypatch):
    import importlib
    from hcu_adapter.extensions import ExtensionContext
    extension = importlib.reload(importlib.import_module('hcu_vllm_das.hy4_frontend'))
    monkeypatch.setenv('VLLM_HCU_ENABLE_BYTELEVEL_DETOKENIZER_TAIL', '0')
    with pytest.raises(ValueError, match='requires'):
        extension.activate(ExtensionContext('0.5.22', '0.33.0',
            requested_capabilities={'bytelevel-prompt-tail'}))


def bind_host(extension, context):
    from hcu_adapter.extensions import activate_extensions, ExtensionCommitError
    from hcu_adapter.infra.runtime_lifecycle import ProcessLocalLifecycle
    host = ProcessLocalLifecycle(runtime_action='runtime', error_type=ExtensionCommitError)
    def start():
        reports = activate_extensions(context,
            entry_points=[SimpleNamespace(name='hy4', load=lambda: extension.extension_spec)],
            health_check_sink=host.record_extension_health)
        host.record_extension_reports(reports)
    host.run_once('runtime', start)
    return host


def test_extension_owns_publication_and_latches_drift(monkeypatch):
    import importlib
    from hcu_adapter.extensions import ExtensionContext, ExtensionCommitError
    extension = importlib.reload(importlib.import_module('hcu_vllm_das.hy4_frontend'))
    class Detokenizer:
        def __init__(self, tokenizer, request):
            pass
    module = SimpleNamespace(FastIncrementalDetokenizer=Detokenizer)
    monkeypatch.setenv('VLLM_HCU_ENABLE_BYTELEVEL_DETOKENIZER_TAIL', '1')
    monkeypatch.setattr(extension, 'import_module', lambda name: module)
    context = ExtensionContext('0.5.22', '0.33.1+vendor')
    host = bind_host(extension, context)
    constructor = Detokenizer.__init__
    extension.activate(context)
    assert Detokenizer.__init__ is constructor
    Detokenizer.__init__ = lambda *args: None
    with pytest.raises(ExtensionCommitError):
        host.require_extension_healthy('bytelevel-prompt-tail')
    Detokenizer.__init__ = constructor
    with pytest.raises(ExtensionCommitError):
        host.require_extension_healthy('bytelevel-prompt-tail')


@pytest.mark.parametrize('value', ['0', 'bad'])
def test_extension_cannot_recover_from_published_policy_drift(monkeypatch, value):
    import importlib
    from hcu_adapter.extensions import ExtensionContext, ExtensionCommitError
    extension = importlib.reload(importlib.import_module('hcu_vllm_das.hy4_frontend'))
    class Detokenizer:
        def __init__(self, tokenizer, request):
            pass
    module = SimpleNamespace(FastIncrementalDetokenizer=Detokenizer)
    monkeypatch.setenv('VLLM_HCU_ENABLE_BYTELEVEL_DETOKENIZER_TAIL', '1')
    monkeypatch.setattr(extension, 'import_module', lambda name: module)
    context = ExtensionContext('0.5.22', '0.33.0')
    host = bind_host(extension, context)
    monkeypatch.setenv('VLLM_HCU_ENABLE_BYTELEVEL_DETOKENIZER_TAIL', value)
    with pytest.raises(ExtensionCommitError):
        host.require_extension_healthy('bytelevel-prompt-tail')
    monkeypatch.setenv('VLLM_HCU_ENABLE_BYTELEVEL_DETOKENIZER_TAIL', '1')
    with pytest.raises(ExtensionCommitError):
        host.require_extension_healthy('bytelevel-prompt-tail')


@pytest.mark.parametrize('prefix', ['汉', 'abc', '😀', '\ufffd'])
@pytest.mark.parametrize('stop', [None, 'END', '汉'])
@pytest.mark.parametrize('minimum', [0, 3])
@pytest.mark.parametrize('include', [False, True])
def test_target_033_real_constructor_and_stop_updates(prefix, stop, minimum, include):
    cls = _target_constructor()
    t = tokenizer()
    request = SimpleNamespace(request_id='test', prompt_token_ids=t.encode(prefix * 100).ids,
        sampling_params=SimpleNamespace(stop=stop, min_tokens=minimum,
            include_stop_str_in_output=include, skip_special_tokens=True,
            spaces_between_special_tokens=True))
    baseline = cls(SimpleNamespace(_tokenizer=t), request)
    install(SimpleNamespace(FastIncrementalDetokenizer=cls))
    candidate = cls(SimpleNamespace(_tokenizer=t), request)
    tokens = t.encode('hello 汉END world').ids
    for i in range(0, len(tokens), 3):
        batch = tokens[i:i + 3]
        assert candidate.update(batch, False) == baseline.update(batch, False)
        assert candidate.output_token_ids == baseline.output_token_ids
        assert candidate.get_next_output_text(False, True) == baseline.get_next_output_text(False, True)
    assert candidate.get_next_output_text(True, False) == baseline.get_next_output_text(True, False)


def _target_constructor():
    """Execute the pinned Core class bodies, isolating imports, not their logic."""
    import ast
    import os
    import sys
    from abc import ABC, abstractmethod
    from bisect import bisect_left
    from pathlib import Path
    import tokenizers
    core = os.environ.get('VLLM_TARGET_ROOT')
    if not core:
        pytest.skip('set VLLM_TARGET_ROOT to replay the real 0.33 source')
    source = Path(core) / 'vllm/v1/engine/detokenizer.py'
    parsed = ast.parse(source.read_text(encoding='utf-8'))
    names = {'IncrementalDetokenizer', 'BaseIncrementalDetokenizer',
             'FastIncrementalDetokenizer', 'check_stop_strings'}
    nodes = [n for n in parsed.body if isinstance(n, (ast.ClassDef, ast.FunctionDef)) and n.name in names]
    assert {n.name for n in nodes} == names
    nodes.insert(0, ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0))
    replay = ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[]))
    namespace = dict(__name__="vllm.v1.engine.detokenizer", sys=sys, ABC=ABC,
                     abstractmethod=abstractmethod, bisect_left=bisect_left,
                     tokenizers=tokenizers, INVALID_PREFIX_ERR_MSG='Invalid prefix encountered')
    exec(compile(replay, str(source), 'exec'), namespace)
    return namespace['FastIncrementalDetokenizer']


def test_dsv41_real_constructor_keeps_request_and_output(monkeypatch):
    from unittest.mock import Mock

    import tokenizers

    from hcu_vllm_das import hy4_detokenizer
    cls = _target_constructor()
    tk, req = _dsv41_case()
    req.request_id = 'test'
    req.sampling_params.min_tokens = 0
    req.sampling_params.include_stop_str_in_output = False
    ids = req.prompt_token_ids
    baseline = cls(tk, req)
    install(SimpleNamespace(FastIncrementalDetokenizer=cls))
    observed = []
    native = tokenizers.decoders.DecodeStream
    # The extension checks stream ownership. Observe its selected view without
    # replacing the native stream or the Core constructor.
    select = hy4_detokenizer._dsv41_priming_request
    generic = Mock(wraps=hy4_detokenizer.choose_prompt_tail)
    monkeypatch.setattr(hy4_detokenizer, "choose_prompt_tail", generic)

    def observe(tokenizer, request):
        view = select(tokenizer, request)
        observed.append(len(view.prompt_token_ids))
        return view

    monkeypatch.setattr(hy4_detokenizer, "_dsv41_priming_request", observe)
    result = cls(tk, req)
    assert type(result.stream) is native
    if tokenizers.__version__ == "0.23.3":
        assert observed == [16]
        generic.assert_not_called()
    else:
        # Core initializes the full stream before the existing ByteLevel fallback.
        assert observed == []
        generic.assert_called_once()
        assert generic.call_args.args[1] is ids
    assert ids is req.prompt_token_ids and len(ids) == 4096
    output = tk._tokenizer.encode("a").ids
    assert result.update(output, False) == baseline.update(output, False)
    assert result.output_token_ids == baseline.output_token_ids == output
    assert result.get_next_output_text(True, False) == baseline.get_next_output_text(True, False)


def _dsv41_case():
    class DSV41Tokenizer:
        __module__ = "vllm.tokenizers.deepseek_v41"

    tk = DSV41Tokenizer()
    tk._tokenizer = tokenizer()
    request = SimpleNamespace(
        prompt_token_ids=tk._tokenizer.encode("abcd" * 1024).ids,
        sampling_params=SimpleNamespace(max_tokens=1, skip_special_tokens=True, stop=None))
    return tk, request


@pytest.mark.parametrize("version", ["0.23.2", "0.23.3"])
def test_native_dsv41_priming_version_gate(monkeypatch, version):
    import tokenizers

    class Detokenizer:
        def __init__(self, tokenizer, request):
            self.ids = request.prompt_token_ids
            self.tokenizer = tokenizer._tokenizer
            self.skip_special_tokens = True
            self.stream = decoders.DecodeStream(ids=self.ids, skip_special_tokens=True)

    monkeypatch.setattr(tokenizers, "__version__", version)
    monkeypatch.setattr(Detokenizer.__init__, "__module__", "vllm.v1.engine.detokenizer")
    tk, request = _dsv41_case()
    ids = request.prompt_token_ids
    original = Detokenizer(tk, request)
    assert install(SimpleNamespace(FastIncrementalDetokenizer=Detokenizer))
    result = Detokenizer(tk, request)
    if version == "0.23.3":
        assert result.ids == ids[-16:]
    else:
        assert result.ids is ids
    assert request.prompt_token_ids is ids and len(ids) == 4096
    for token in tk._tokenizer.encode("汉🙂!").ids:
        expected = original.stream.step(original.tokenizer, token)
        assert result.stream.step(result.tokenizer, token) == expected


def test_dsv41_special_tokens_and_utf8_boundary():
    from hcu_vllm_das.hy4_detokenizer import _dsv41_priming_request
    tk, request = _dsv41_case()
    t = tk._tokenizer
    t.add_special_tokens(["<skip>"])
    request.prompt_token_ids.extend([t.token_to_id("<skip>")] * 16)
    short = _dsv41_priming_request(tk, request)
    assert short.prompt_token_ids == request.prompt_token_ids[-17:]
    request.prompt_token_ids.extend([t.token_to_id("<skip>")] * 16)
    assert _dsv41_priming_request(tk, request) is request
    request.prompt_token_ids.extend(t.encode("a" * 32 + "汉").ids[:-1])
    assert _dsv41_priming_request(tk, request) is request


@pytest.mark.parametrize("reason", ["short", "stop", "multiple", "special", "other", "decoder", "embeds"])
def test_preserve_core_request(reason):
    from hcu_vllm_das.hy4_detokenizer import _dsv41_priming_request
    tk, req = _dsv41_case()
    if reason == "short":
        req.prompt_token_ids.pop()
    elif reason == "stop":
        req.sampling_params.stop = ["stop"]
    elif reason == "multiple":
        req.sampling_params.max_tokens = 2
    elif reason == "special":
        req.sampling_params.skip_special_tokens = False
    elif reason == "other":
        tk = SimpleNamespace(_tokenizer=tk._tokenizer)
    elif reason == "decoder":
        tk._tokenizer.decoder = decoders.WordPiece()
    else:
        req.prompt_embeds = object()
    assert _dsv41_priming_request(tk, req) is req
