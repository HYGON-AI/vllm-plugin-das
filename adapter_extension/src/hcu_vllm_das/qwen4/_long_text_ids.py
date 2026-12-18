# SPDX-License-Identifier: Apache-2.0
"""Exact guarded IDs for long Qwen4 completion text; chat stays native."""
import hashlib
import inspect
from pathlib import Path

_MODEL = '/model_fast/Qwen4-35B-A3B-w4a8-GPTQ-compressed-tensors'
_SOURCE_SHA = '90acaf772ae289794cd66414b96daf338ec5620443393ff81db9bd74d7da799f'
_RENDERER_SHA = '949a5f1030650aea39f45ef58a1b0b71a490500e789dfad28fb664c8020b709f'
_OPTIONS = frozenset(('truncation', 'max_length', 'add_special_tokens'))


def make_plan(tokenizer, base_method):
    # Only the audited local tokenizer and renderer API. A different model,
    # revision or base implementation always keeps the stock call.
    if tokenizer is None:
        return None
    try:
        owners = [c for c in type(tokenizer).__mro__ if c.__name__ == 'Qwen4Tokenizer']
        if len(owners) != 1:
            return None
        owner = owners[0]
        sha = lambda obj: hashlib.sha256(Path(inspect.getsourcefile(obj)).read_bytes()).hexdigest()
        if sha(owner) != _SOURCE_SHA or sha(base_method) != _RENDERER_SHA:
            return None
        if Path(tokenizer.vocab_file).resolve() != (Path(_MODEL) / 'tiktoken.model').resolve():
            return None
        if len(tokenizer) != 248320 or tokenizer.vocab_size != 248320:
            return None
        if tokenizer.split_special_tokens or getattr(tokenizer, 'do_lower_case', False) or getattr(tokenizer, 'add_prefix_space', False):
            return None
        if tokenizer.bos_token_id is not None or tokenizer.prepare_for_tokenization(' XYé\x00')[0] != ' XYé\x00':
            return None
        impl = tokenizer.model
        added = tokenizer.added_tokens_encoder
        all_items = impl.special_tokens_set
        if len(all_items) != 276 or len(added) != 33 or not set(tokenizer.all_special_tokens) <= added.keys():
            return None
        supplied = tokenizer.added_tokens_decoder
        for tag, idx in added.items():
            obj = supplied.get(idx)
            if not obj or obj.content != tag or any((obj.lstrip, obj.rstrip, obj.single_word, obj.normalized)):
                return None
            if tag not in all_items or impl.encode_single_token(tag) != idx:
                return None
        # No special token may contain or overlap another (even itself).
        # HF removes its added specials first, then applies tiktoken to each
        # gap; with non-overlapping matches that is exactly one tiktoken pass.
        prefixes = {v[:i] for v in all_items for i in range(1, len(v))}
        suffixes = {v[i:] for v in all_items for i in range(1, len(v))}
        if prefixes & suffixes or any(a in b for a in all_items for b in all_items if a != b):
            return None
        vocab = tokenizer.encoder
        if len(vocab) != 248320 or any(added.get(s, vocab.get(s)) != i for i, s in tokenizer.decoder.items()):
            return None
        return _LongIds(tokenizer, impl, added, tuple(sorted(tokenizer.all_special_tokens)), tokenizer.tokens_trie)
    except (AttributeError, OSError, TypeError, ValueError, KeyError):
        return None


class _LongIds:
    def __init__(self, tokenizer, impl, added, special, trie):
        self.tokenizer = tokenizer
        self.impl = impl
        self.added = dict(added)
        self.special = special
        self.trie = trie

    def get(self, tokenizer, text, options):
        if tokenizer is not self.tokenizer or type(text) is not str or len(text) < 4096:
            return None
        if type(options) is not dict or options.keys() - _OPTIONS:
            return None
        add_specials = options.get('add_special_tokens')
        truncate = options.get('truncation')
        limit = options.get('max_length')
        if type(add_specials) is not bool or type(truncate) is not bool:
            return None
        if limit is not None and (type(limit) is not int or limit <= 0):
            return None
        if truncate and limit is None:
            return None
        if (tokenizer.model is not self.impl or tokenizer.tokens_trie is not self.trie or tokenizer.added_tokens_encoder != self.added
                or tokenizer.split_special_tokens or getattr(tokenizer, 'do_lower_case', False) or getattr(tokenizer, 'add_prefix_space', False)
                or tuple(sorted(tokenizer.all_special_tokens)) != self.special or tokenizer.bos_token_id is not None):
            return None
        try:
            text.encode('utf-8', errors='strict')  # Delegate malformed Unicode to stock.
            ids = self.impl.encode(text, allowed_special='all')
        except (UnicodeError, ValueError):
            return None
        if truncate and len(ids) > limit:
            # Preserve stock truncation-side behavior, warnings and errors.
            return None
        return tokenizer.build_inputs_with_special_tokens(ids) if add_specials else ids
