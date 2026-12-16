"""Experimental single-model, text-only CPU tokenizer for an isolated server process.

Do not use on arbitrary tokenizer definitions. No continuation state is shared
between requests. The threadpool never runs on the client or in GPU workers.
"""
from concurrent.futures import ThreadPoolExecutor
from functools import wraps
import hashlib
import logging
import threading

from parallel_encode import pieces

log = logging.getLogger(__name__)
BACKEND_SHA = "98d20b54e7888fc2276d4acaff052bab5a92795e80c4b6bd7a031729bc6d8ce0"
KEYS = frozenset(("conversation", "tools", "documents", "chat_template", "tokenize",
                  "return_dict", "add_generation_prompt", "continue_final_message",
                  "reasoning_effort", "enable_thinking"))


def text_only(kwargs):
    if (not kwargs.keys() <= KEYS or kwargs.get("return_dict") is not False
            or kwargs.get("tokenize") is not True or kwargs.get("tools") is not None
            or kwargs.get("documents") is not None or kwargs.get("continue_final_message")
            or not isinstance(kwargs.get("chat_template"), str)):
        return False
    messages = kwargs.get("conversation")
    if not isinstance(messages, list) or not messages:
        return False
    length = 0
    for message in messages:
        if not isinstance(message,dict) or message.keys()-{"role", "content"}:
            return False
        content = message.get("content")
        if isinstance(content, str):
            length += len(content)
        elif isinstance(content, list):
            for part in content:
                if (not isinstance(part,dict) or part.get("type") != "text"
                        or not isinstance(part.get("text"),str)):
                    return False
                length += len(part["text"])
        else:
            return False
    return 131072 <= length <= 2048000


def make_parallel_apply(tokenizer, workers=8):
    from tokenizers import Tokenizer
    import tokenizers
    import transformers

    if (tokenizers.__version__, transformers.__version__) != ("0.23.3", "5.20.2"):
        raise ValueError('Unverified tokenizer libraries')
    native = tokenizer.apply_chat_template
    raw = tokenizer.backend_tokenizer.to_str()
    if (hashlib.sha256(raw.encode()).hexdigest() != BACKEND_SHA or tokenizer.split_special_tokens
            or tokenizer.backend_tokenizer.encode_special_tokens):
        raise ValueError('Unverified tokenizer backend')
    # A private read-only copy avoids concurrent padding/truncation changes.
    stable = Tokenizer.from_str(raw)
    assert stable.padding is None and stable.truncation is None
    executor = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="hy4-tok")
    first = threading.Event()

    def encode(item):
        return stable.encode_batch_fast([item], add_special_tokens=False)[0].ids

    @wraps(native)
    def apply(*args, **kwargs):
        if args or not text_only(kwargs):
            return native(*args, **kwargs)
        rendered = native(**dict(kwargs, tokenize=False))
        if not isinstance(rendered, str):
            return native(*args, **kwargs)
        chunks = list(pieces(rendered, 16384))
        encoded = executor.map(encode, chunks)
        ids = []
        for tokens in encoded:
            ids.extend(tokens)
        if not first.is_set():
            # Include the full normal encoder on the first hit before enabling.
            baseline = stable.encode(rendered, add_special_tokens=False).ids
            if baseline != ids:
                raise RuntimeError('Segmented tokenization disagrees with the standard tokenizer')
            first.set()
            log.warning("HY4 segmented prompt IDs verified, %d parts, %d threads",
                        len(chunks), workers)
        return ids
    return apply, executor


def install():
    """Called in the experiment's single API process, before renderer construction."""
    from vllm.renderers.hf import HfRenderer
    import os
    if os.environ.get("HY4_SEGMENTED_PROMPT") != "1":
        raise RuntimeError("Dedicated experiment only")
    if os.environ.get("TOKENIZERS_PARALLELISM", "").lower() != "false":
        raise RuntimeError("Avoid nested threading")
    native = HfRenderer.__init__

    @wraps(native)
    def build(renderer, *args, **kwargs):
        native(renderer, *args, **kwargs)
        tok = renderer.tokenizer
        if tok is None or not tok.is_fast:
            return
        try:
            apply, executor = make_parallel_apply(tok)
        except (AttributeError, ValueError) as err:
            log.warning('Using standard tokenizer: %s', err)
            return
        tok.apply_chat_template = apply
        renderer._resources.callback(executor.shutdown, wait=False)
    HfRenderer.__init__ = build
