"""Prefer a known cache owner through a short queue only while the replica has headroom."""


def reusable(waiting, running, pressure, inflight, limit):
    if not (0 <= pressure < .95 and 0 <= inflight < limit and 0 <= running < limit
            and 0 <= waiting < limit):
        return False
    # Same single client as LocalRoute; one in-flight floor and one async snapshot.
    # A queue at > 50% KV usage also gets an extra penalty in the native policy.
    if waiting and (pressure > .50 or waiting > 2):
        return False
    return max(running + waiting, inflight) < limit
