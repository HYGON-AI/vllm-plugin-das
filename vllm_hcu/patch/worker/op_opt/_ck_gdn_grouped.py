"""Bounded packed groups; preserve per-sequence state across long chunks."""


def plan_groups(boundaries, block=32768):
    assert block > 0 and block % 64 == 0
    assert len(boundaries) >= 2 and boundaries[0] == 0
    assert all(b > a for a, b in zip(boundaries, boundaries[1:]))
    groups, current, tokens = [], [], 0
    for sequence, (lo, hi) in enumerate(zip(boundaries, boundaries[1:])):
        for start in range(lo, hi, block):
            end = min(start + block, hi)
            if current and tokens + end - start > block:
                groups.append(tuple(current))
                current, tokens = [], 0
            assert not current or current[-1][0] != sequence
            current.append((sequence, start, end))
            tokens += end - start
    if current:
        groups.append(tuple(current))
    return tuple(groups)


def grouped_prefill(q, k, v, g, beta, initial_state, boundaries, kernel, flags, block=32768, *,
                    packed_cu=None):
    import torch

    if q.shape[1] <= block:
        cu = packed_cu
        if cu is None and len(boundaries) > 2:
            cu = torch.tensor(boundaries, dtype=torch.int64, device=q.device)
        return kernel(q[0], k[0], v[0], g[0], beta[0], None,
                      initial_state=initial_state, cu_seqlens=cu,
                      scale=128 ** -.5, **flags)
    output = torch.empty_like(v[0])
    final = torch.empty((len(boundaries) - 1, 32, 128, 128),
                        dtype=torch.float32, device=q.device)
    carry = None
    carry_sequence = None
    for group in plan_groups(boundaries, block):
        first, start, _ = group[0]
        last, _, end = group[-1]
        assert len(group) == last - first + 1
        state = initial_state[first:last + 1] if initial_state is not None else None
        if carry is not None:
            assert carry_sequence == first
            if len(group) == 1:
                state = carry
            elif state is None:
                # Build the packed input directly, avoiding a second zero tail.
                state = carry.new_empty((len(group), *carry.shape[1:]))
                state[:1].copy_(carry)
                state[1:].zero_()
            else:
                state = torch.cat((carry, state[1:]), dim=0)
            del carry
        # Single-sequence groups use the validated fixed entry. Packed groups
        # still use native derive_meta (including its D2H); do not claim this
        # prototype removes every synchronization.
        cu = (torch.tensor([0] + [hi - start for _, _, hi in group],
                           dtype=torch.int64, device=q.device)
              if len(group) > 1 else None)
        part, states = kernel(q[0, start:end], k[0, start:end], v[0, start:end],
                              g[0, start:end], beta[0, start:end], None,
                              initial_state=state, cu_seqlens=cu,
                              scale=128 ** -.5, **flags)
        output[start:end].copy_(part)
        final[first:last + 1].copy_(states)
        # CK output/state own storage. Keep the incomplete sequence's state
        # alive; never use the writable global destination as an initial state.
        carry = states[-1:] if end < boundaries[last + 1] else None
        carry_sequence = last if carry is not None else None
        # Release completed states before the next CK workspace allocation.
        del part, states, state
    return output, final
