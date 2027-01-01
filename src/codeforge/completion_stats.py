"""Optional, content-free counters for batched generation."""

from collections import Counter

from . import coder


def termination(tokens, stop, end_ids, limit):
    """Count new tokens through the stop, excluding padding appended for other rows."""
    if stop:
        return [stop, "eos" if tokens[stop - 1] in end_ids else "fence"]
    for position, token in enumerate(tokens, 1):
        if token in end_ids:
            return [position, "eos"]
    return [len(tokens), "limit" if len(tokens) == limit else "other"]


def check(rows, n, profile, limit):
    """An explicit stop on the last permitted token is still a stop."""
    if not isinstance(rows, list) or len(rows) != n:
        raise ValueError("Expected one diagnostic record per generation")
    for row in rows:
        if not isinstance(row, list) or len(row) != 2:
            raise ValueError("Expected a token count and stop reason")
        size, stop = row
        if (
            type(size) is not int
            or not 0 < size <= limit
            or stop not in ("eos", "fence", "limit", "other")
            or (stop == "limit" and size != limit)
            or (stop == "other" and size == limit)
            or (stop == "fence" and profile not in (*coder.FENCED, "coder-3b"))
        ):
            raise ValueError("Inconsistent output length or stop reason")


def summarize(rows, answers):
    """Invalid refers to extraction, before running tests or checking syntax."""
    if len(rows) != len(answers):
        raise ValueError("Mismatched predictions and diagnostics")
    stops, invalid = Counter(), Counter()
    tokens = failed = 0
    for (size, stop), answer in zip(rows, answers):
        stops[stop] += 1
        tokens += size
        if not answer:
            invalid[stop] += 1
            failed += size
    return dict(
        output_tokens=tokens,
        invalid_tokens=failed,
        stops=dict(sorted(stops.items())),
        invalid_by_stop=dict(sorted(invalid.items())),
    )
