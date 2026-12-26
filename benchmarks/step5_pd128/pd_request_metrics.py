"""Per-request and batch metrics for the colocated 3P8/D16 proxy benchmark."""

import json
import math
from pathlib import Path


def percentile(values, quantile):
    ordered = sorted(values)
    if not ordered:
        return None
    index = (len(ordered) - 1) * quantile
    lower = int(index)
    higher = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (ordered[higher] - ordered[lower]) * (index - lower)


def _transfer_key(item):
    """Legacy proxies emit one fresh transfer_id per attempt."""
    transfer = item.get('transfer_id')
    if not isinstance(transfer, str) or not transfer.strip():
        raise ValueError('missing or invalid transfer_id')
    attempt = item.get('transfer_attempt_id')
    if 'transfer_attempt_id' in item and (not isinstance(attempt, str) or not attempt.strip()):
        raise ValueError('invalid transfer_attempt_id')
    return transfer, attempt


def summarize_pd(rows, events, concurrency, *, proxy_finish_fallback=False):
    """Use one monotonic clock for the client and the proxy on the same host.

    When business IDs are reused, rows and proxy events must carry the
    same transfer_attempt_id for each retry. Never guess from event order.
    """
    if not rows or concurrency <= 0:
        raise ValueError('expected request rows and positive concurrency')
    admission, done = {}, {}
    for event in events:
        kind = event['event']
        if kind not in ('request', 'done'):
            continue
        target = admission if kind == 'request' else done
        key = _transfer_key(event)
        if key in target:
            raise ValueError(f'duplicate proxy {kind} for transfer attempt {key!r}')
        target[key] = event
    origin = min(row['request_start_timestamp'] for row in rows)
    seen_ids = set()
    seen_transfers = set()
    records = []
    for row in rows:
        request_id = row['request_id']
        if request_id in seen_ids:
            raise ValueError(f'duplicate request ID {request_id!r}')
        seen_ids.add(request_id)
        # Failed requests can terminate before receiving a transfer ID.
        transfer = _transfer_key(row) if row.get('transfer_id') else None
        if transfer is not None:
            if transfer in seen_transfers:
                raise ValueError(f'duplicate client row for transfer attempt {transfer!r}')
            seen_transfers.add(transfer)
        request = admission.get(transfer)
        start = row['request_start_timestamp']
        admitted = request.get('proxy_admitted', request.get('perf_counter')) if request else None
        first = row.get('first_token_timestamp')
        last = row.get('last_token_timestamp')
        finish = row.get('request_finish_timestamp')
        if finish is None and proxy_finish_fallback and transfer in done and last is not None:
            finish = max(last, done[transfer]['perf_counter'])
        output_tokens = row['completion_tokens']
        success = row['strict_stream_valid']
        if not isinstance(success, bool):
            raise ValueError(f'invalid strict_stream_valid for request {request_id!r}')
        if success:
            if None in (admitted, first, last, finish):
                raise ValueError(f'missing timestamps for request {request_id!r}')
            if not (all(math.isfinite(t) for t in (start, admitted, first, last, finish))
                    and start <= admitted <= first <= last <= finish and output_tokens > 0):
                raise ValueError(f'invalid timestamps or output count for request {request_id!r}')
        relative = lambda value: None if value is None else value - origin
        records.append({'request_id': request_id, 'concurrency': concurrency, 'mode': 'PD',
                        't_submit': relative(start), 't_admit': relative(admitted),
                        't_first_token': relative(first), 't_last_token': relative(last),
                        't_finish': relative(finish), 'input_tokens': row['input_tokens'],
                        'output_tokens': output_tokens, 'success': success})
    records.sort(key=lambda record: (record['t_submit'], record['request_id']))
    successful = [record for record in records if record['success']]
    ttfts = [1000 * (r['t_first_token'] - r['t_submit']) for r in successful]
    tpots = [1000 * (r['t_last_token'] - r['t_first_token']) / (r['output_tokens'] - 1)
             for r in successful if r['output_tokens'] > 1]
    input_tokens = sum(r['input_tokens'] for r in successful)
    output_tokens = sum(r['output_tokens'] for r in successful)
    # Even a failed request contributes to wall time. A missing EOF makes
    # the batch end unknown, so preserve counts and latencies but withhold TPS.
    finishes = [r['t_finish'] for r in records
                if r['t_finish'] is not None and math.isfinite(r['t_finish'])
                and r['t_finish'] >= r['t_submit']]
    missing_finishes = len(records) - len(finishes)
    duration = None if missing_finishes else max(finishes)
    return records, {
        'mode': 'PD', 'concurrency': concurrency, 'request_count': len(records),
        'success_count': len(successful), 'tpot_sample_count': len(tpots), 'batch_seconds': duration,
        'missing_finish_count': missing_finishes,
        'input_tokens': input_tokens, 'output_tokens': output_tokens,
        'ttft_p50_ms': percentile(ttfts, .50), 'ttft_p90_ms': percentile(ttfts, .90),
        'tpot_p50_ms': percentile(tpots, .50), 'tpot_p90_ms': percentile(tpots, .90),
        'output_tps': output_tokens / duration if duration is not None and duration > 0 else None,
        'total_tps': (input_tokens + output_tokens) / duration if duration is not None and duration > 0 else None,
        'finish_clock': 'max(last_token,proxy_done)' if proxy_finish_fallback else 'client_stream_eof',
    }


def write_pd_metrics(folder: Path, rows, events, concurrency):
    records, summary = summarize_pd(rows, events, concurrency)
    with (folder / 'pd-requests.jsonl').open('w', encoding='utf-8') as stream:
        for record in records:
            stream.write(json.dumps(record, separators=(',', ':')) + '\n')
    (folder / 'pd-metrics.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    return summary
