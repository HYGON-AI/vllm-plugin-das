# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Bounded ByteLevel prompt priming; Core retains all output/stop handling."""
from copy import copy
from functools import wraps
import inspect
import logging

import tokenizers
from tokenizers import Tokenizer
from tokenizers.decoders import ByteLevel, DecodeStream

_OWNER = '_hcu_bytelevel_tail_constructor'


def choose_prompt_tail(tokenizer, prompt_token_ids, skip_special_tokens, *, dsv4_decode=False):
    if (not prompt_token_ids or len(prompt_token_ids) <= 32
            or type(tokenizer.decoder) is not ByteLevel):
        return prompt_token_ids
    # Search adjacent UTF-8 boundaries with work independent of prompt length.
    # An earlier replacement character can mask a clean, shorter suffix.
    sizes = (32, 33, 34, 35, 64, 65, 66, 67, 4, 5, 6, 7)
    if dsv4_decode:
        sizes += (3, 2, 1)
    for size in sizes:
        if size >= len(prompt_token_ids):
            continue
        tail = prompt_token_ids[-size:]
        try:
            decoded = tokenizer.decode(tail, skip_special_tokens=skip_special_tokens)
        except (OverflowError, TypeError, ValueError):
            return prompt_token_ids
        if decoded and '\ufffd' not in decoded:
            return tail
    return prompt_token_ids


def _dsv41_priming_request(tokenizer, request):
    """Only the native one-token detokenizer receives a short-lived request view."""
    ids = request.prompt_token_ids
    if type(ids) is not list or len(ids) < 4096:
        return request
    params = getattr(request, 'sampling_params', None)
    if (getattr(params, 'max_tokens', None) != 1
            or not getattr(params, 'skip_special_tokens', False)
            or getattr(params, 'stop', None)
            or getattr(request, 'prompt_embeds', None) is not None
            or not any(c.__module__ == 'vllm.tokenizers.deepseek_v41'
                       for c in type(tokenizer).__mro__)):
        return request
    backend = getattr(tokenizer, '_tokenizer', None)
    if type(backend) is not Tokenizer or type(backend.decoder) is not ByteLevel:
        return request

    # A non-skipped ASCII token gives a UTF-8 boundary even when the preceding
    # bytes are incomplete. Don't shorten an unresolved trailing character.
    try:
        for size in range(16, 33):
            anchor = backend.decode([ids[-size]], skip_special_tokens=True)
            if not anchor or not anchor.isascii():
                continue
            tail = ids[-size:]
            text = backend.decode(tail, skip_special_tokens=True)
            if not text.startswith(anchor) or text.endswith('\ufffd'):
                break
            view = copy(request)
            if view is not request:
                view.prompt_token_ids = tail
                return view
            break
    except (AttributeError, OverflowError, TypeError, ValueError, RuntimeError):
        pass
    return request


def install(module, *, dsv4_decode=False):
    """Install once at frontend construction, without replacing DecodeStream."""
    cls = module.FastIncrementalDetokenizer
    original = cls.__init__
    owner = vars(cls).get(_OWNER)
    if owner is not None:
        if original is not owner:
            raise RuntimeError('ByteLevel constructor ownership changed; restart')
        return False
    params = tuple(inspect.signature(original).parameters)
    if params != ('self', 'tokenizer', 'request'):
        raise ValueError('Unsupported FastIncrementalDetokenizer constructor')

    # In 0.33 the stock constructor primes DecodeStream from all IDs. Avoid
    # constructing that first stream for the audited DSV4.1 one-token case.
    native = (original.__module__ == 'vllm.v1.engine.detokenizer'
              and not hasattr(original, '__wrapped__')
              and tokenizers.__version__ == '0.23.3'
              and DecodeStream.__module__ == 'tokenizers.decoders')
    reported = False

    @wraps(original)
    def constructor(self, tokenizer, request):
        nonlocal reported
        if native and tokenizers.decoders.DecodeStream is DecodeStream:
            view = _dsv41_priming_request(tokenizer, request)
            if view is not request:
                original(self, tokenizer, view)
                if not reported:
                    logging.getLogger('vllm.' + __name__).info(
                        'DSV4.1 ByteLevel single-token prompt tail active')
                    reported = True
                return
        original(self, tokenizer, request)
        if (type(self.tokenizer) is not Tokenizer
                or type(self.stream) is not DecodeStream
                or DecodeStream.__module__ != 'tokenizers.decoders'):
            return
        ids = request.prompt_token_ids
        tail = choose_prompt_tail(self.tokenizer, ids, self.skip_special_tokens,
                                  dsv4_decode=dsv4_decode)
        if tail is not ids:
            self.stream = DecodeStream(
                ids=tail, skip_special_tokens=self.skip_special_tokens)

    setattr(cls, _OWNER, constructor)
    cls.__init__ = constructor
    return True
