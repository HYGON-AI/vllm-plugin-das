"""Verified plain-text encoder after template rendering, scoped to one server process."""
from concurrent.futures import ThreadPoolExecutor
from functools import wraps
import hashlib
import os
from threading import Event

from parallel_encode import pieces
from parallel_chat import BACKEND_SHA


def eligible(prompt, params):
    text = prompt.get("prompt")
    return (isinstance(text, str) and 131072 <= len(text) <= 2048000
            and prompt.keys() <= {"prompt", "cache_salt"}
            and params.add_special_tokens is False and not params.return_token_offsets
            and params.truncate_prompt_tokens is None and params.truncation_side is None
            and params.pad_prompt_tokens is None)


def make(tok):
    import tokenizers
    import transformers
    if (tokenizers.__version__, transformers.__version__) != ("0.23.3", "5.20.2"):
        raise ValueError("Check installed tokenizer libraries")
    raw = tok.backend_tokenizer.to_str()
    if (hashlib.sha256(raw.encode()).hexdigest() != BACKEND_SHA or tok.split_special_tokens
            or tok.backend_tokenizer.encode_special_tokens):
        raise ValueError("Check tokenizer backend and added token rules")
    stable = tokenizers.Tokenizer.from_str(raw)
    if stable.padding is not None or stable.truncation is not None:
        raise ValueError("Unexpected default padding or truncation")
    pool = ThreadPoolExecutor(max_workers=8, thread_name_prefix="hy4-prompt")

    def ids(piece):
        return stable.encode_batch_fast([piece], add_special_tokens=False)[0].ids

    def encode(text):
        result = []
        for block in pool.map(ids, pieces(text, 16384)):
            result.extend(block)
        return result

    return encode, pool


def install():
    from vllm.renderers.hf import HfRenderer
    if (os.environ.get('HY4_PARALLEL_PROMPT') != '1'
            or os.environ.get('TOKENIZERS_PARALLELISM') != 'false'
            or os.environ.get('HY4_SEGMENTED_PROMPT') == '1'):
        raise RuntimeError('Dedicated isolated renderer trial only')
    original = HfRenderer._tokenize_prompt
    init = HfRenderer.__init__
    if hasattr(HfRenderer, "_hy4_original_tokenize"):
        raise RuntimeError('Renderer already wrapped')

    @wraps(original)
    def tokenize(self, prompt, params):
        encode = getattr(self, '_hy4_encode', None)
        if encode is None or not eligible(prompt, params):
            return original(self, prompt, params)
        kwargs = params.get_encode_kwargs()
        if (kwargs.keys() - {'truncation', 'max_length', 'add_special_tokens'}
                or kwargs.get('add_special_tokens') is not False):
            return original(self, prompt, params)
        result = encode(prompt['prompt'])
        limit = kwargs.get('max_length')
        if limit is not None and len(result) >= limit:
            return original(self, prompt, params)
        if not self._hy4_checked.is_set():
            ref = original(self, prompt, params)
            if ref['prompt_token_ids'] != result:
                raise RuntimeError('Parallel prompt differs from original renderer')
            self._hy4_checked.set()
            print('HY4 online prompt IDs verified, tokens', len(result), flush=True)
            return ref
        return self._build_tokens_prompt(result, prompt)

    @wraps(init)
    def build(self, *a, **kw):
        init(self, *a, **kw)
        tok = self.tokenizer
        if tok is None or not tok.is_fast:
            return
        encode, pool = make(tok)
        self._resources.callback(pool.shutdown, wait=False)
        self._hy4_encode = encode
        self._hy4_checked = Event()
        print('HY4 online prompt encoder ready', flush=True)

    # BaseRenderer caches the bound method when it creates its async adapter.
    HfRenderer._hy4_original_tokenize = original
    HfRenderer._tokenize_prompt = tokenize
    HfRenderer.__init__ = build
