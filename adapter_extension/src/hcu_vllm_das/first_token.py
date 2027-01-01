# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Versioned Mooncake handoff of a token sampled by the prefiller.

The transferred cache covers the original prompt (N tokens). The sampled
token belongs to the output history, has no KV yet, and is the decoder's
next input. Keep it out of prompt_token_ids: penalties and token limits use
the prompt/output boundary.

Use a private PD marker between the proxy and workers. The public SSE marker
is also used by Layer Split, whose frontend must not process PD handoffs.
"""

from __future__ import annotations

FIRST_TOKEN_KEY = "hcu_mooncake_pd_first_token"
FIRST_TOKEN_SSE_KEY = "hcu_first_token"
FIRST_TOKEN_VERSION = 1
FORCE_USAGE_KEY = "force_include_usage"


def handoff_params(params):
    if not params or FIRST_TOKEN_KEY not in params:
        return None
    handoff = params[FIRST_TOKEN_KEY]
    if (
        not isinstance(handoff, dict)
        or type(handoff.get("version")) is not int
        or handoff["version"] != FIRST_TOKEN_VERSION
    ):
        raise ValueError("Unsupported HCU first-token handoff version")
    return handoff


def seed_token(params, prompt_tokens):
    handoff = handoff_params(params)
    if handoff is None:
        return None
    token_id = handoff.get("token_id")
    if (
        type(token_id) is not int
        or token_id < 0
        or type(handoff.get("prompt_tokens")) is not int
        or handoff["prompt_tokens"] != prompt_tokens
    ):
        raise ValueError("Invalid HCU first-token handoff token or prompt length")
    return token_id


def seed_output_state(state, token_id):
    """Prime incremental decoding and consume text already emitted by P."""
    if getattr(state, "_hcu_first_token_seeded", False):
        return
    if state.detokenizer is None:
        raise ValueError("HCU first-token handoff requires a detokenizer")
    state.detokenizer.update([token_id], stop_terminated=False)
    state.detokenizer.get_next_output_text(finished=False, delta=True)
    state.sent_tokens_offset = 1
    state._hcu_first_token_seeded = True
