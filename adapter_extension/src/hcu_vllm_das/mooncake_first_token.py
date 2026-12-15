# SPDX-License-Identifier: Apache-2.0
"""Versioned first-token handoff for the DSV4.1 Layer Split connector."""

import hashlib
import json
import os

PRODUCER_ENGINE_HEADER = "x-mooncake-expected-producer"
PROMPT_DIGEST_KEY = "hcu_mooncake_prompt_digest"
FIRST_TOKEN_KEY = "hcu_first_token"
FIRST_TOKEN_VERSION = 1
PRODUCER_ENGINE_ID = "producer_engine_id"
DECODE_CONTEXT_LIMIT = "decode_max_model_len"
FORCE_USAGE_KEY = "force_include_usage"
KV_CLEANUP_HEADER = "x-hcu-kv-rejection-cleanup"
ROUTER_RELEASE_BEFORE_ALLOC = "hcu_router_release_before_alloc"
# Only this Router path waits for P's sampled token before contacting D.
SEEDED_TRANSFER_PREFIX = "xfer-seeded-"
FLAG = "VLLM_HCU_MOONCAKE_FIRST_TOKEN"


def prompt_digest(ids):
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode("ascii")).hexdigest()


def enabled():
    return os.environ.get(FLAG, "1") == "1"


def handoff_params(params):
    if not params or FIRST_TOKEN_KEY not in params:
        return None
    handoff = params[FIRST_TOKEN_KEY]
    if not isinstance(handoff, dict) or handoff.get("version") != FIRST_TOKEN_VERSION:
        raise ValueError("Unsupported Mooncake first-token handoff version")
    return handoff


def seed_token(params, prompt_tokens):
    handoff = handoff_params(params)
    if handoff is None:
        return None
    token_id = handoff.get("token_id")
    if type(token_id) is not int or token_id < 0 or handoff.get("prompt_tokens") != prompt_tokens:
        raise ValueError("Invalid Mooncake first-token ID or prompt length")
    return token_id


def identity(handoff):
    return {key: handoff[key] for key in ("version", "token_id", "prompt_tokens")}


def seed_output_state(state, token_id):
    # Prime the incremental detokenizer with the token already emitted by P.
    # This keeps partial UTF-8 bytes for D's next token and advances the offset.
    state.detokenizer.update([token_id], stop_terminated=False)
    state.detokenizer.get_next_output_text(finished=False, delta=True)
    state.sent_tokens_offset = 1
