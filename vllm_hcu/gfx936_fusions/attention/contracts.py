"""Host-visible shape classes for paged attention scheduling."""


def text_class(lengths, max_q):
    """Return the number of leading singleton queries and the tuning cell."""
    b = len(lengths)
    if not b or min(lengths) < 1 or max(lengths) != max_q or max_q <= 1:
        return 0, None
    lead = next((i for i, length in enumerate(lengths) if length != 1), b)
    if not lead:
        return lead, "prompt_single" if b == 1 else "prompt_batch"
    cohort = "one" if b - lead == 1 else "few" if lead * 2 >= b else "many"
    size = "short" if max_q <= 64 else "medium" if max_q <= 2048 else "long"
    return lead, f"extend_{cohort}_{size}"
