# SPDX-License-Identifier: Apache-2.0
"""Single-host HCU V1: prepare D in parallel, admit only P's verified seed.

D performs normal request validation and prompt rendering before waiting for P.
Never submit a synthetic token, an unconfirmed request, or an unverified token
sequence to EngineCore. No extra TCP endpoint. Router and D share a private
Unix socket directory and one random transfer UUID per request.
"""
import asyncio
import functools
import hashlib
import json
import os
import sys
import time
import uuid
from array import array
from pathlib import Path

from .first_token import FIRST_TOKEN_KEY, seed_token


def digest(ids):
    words = array('I', ids)
    if sys.byteorder != 'little':
        words.byteswap()
    return hashlib.sha256(words).hexdigest()


async def join_seed(directory, params, ids):
    transfer = params['transfer_id']
    request_id = str(uuid.UUID(transfer.removeprefix('xfer-')))
    if transfer != 'xfer-' + request_id or not params.get('do_remote_prefill'):
        raise ValueError('Invalid pending HCU transfer')
    async with asyncio.timeout(180):
        reader, writer = await asyncio.open_unix_connection(
            str(directory / request_id), limit=4096
        )
        try:
            writer.write(time.time_ns().to_bytes(8, "little"))
            await writer.drain()
            local = digest(ids)
            receipt = json.loads(await reader.readline())
        finally:
            writer.close()
            await writer.wait_closed()
    if receipt['transfer_id'] != transfer or receipt['digest'] != local:
        raise ValueError('HCU P and D tokenization or transfer mismatch')
    seed = receipt['seed']
    if seed.get('terminal') is not False or seed_token({FIRST_TOKEN_KEY:seed}, len(ids)) is None:
        raise ValueError('Invalid pending first token')
    params[FIRST_TOKEN_KEY] = seed


def install(serving):
    root = os.environ.get('DAS_MOONCAKE_JOIN_DIR')
    if not root:
        return
    directory = Path(root)
    stat = directory.stat()
    if not directory.is_absolute() or stat.st_uid != os.geteuid() or stat.st_mode & 0o077:
        raise ValueError('DAS_MOONCAKE_JOIN_DIR must be an owner-only absolute directory')
    original = serving.render_completion_request

    @functools.wraps(original)
    async def render(self, request, *args, **kwargs):
        params = request.kv_transfer_params or {}
        pending = (params.get(FIRST_TOKEN_KEY) or {}).get('pending') is True
        result = await original(self, request, *args, **kwargs)
        if not pending or not isinstance(result, list):
            return result
        if len(result) != 1 or not result[0].get('prompt_token_ids'):
            raise ValueError('HCU parallel handoff requires one tokenized prompt')
        await join_seed(directory, params, result[0]['prompt_token_ids'])
        return result

    serving.render_completion_request = render
