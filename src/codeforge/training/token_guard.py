"""Experimental one-sided RPO cost on a fixed subset of chosen-answer tokens."""

from difflib import SequenceMatcher

from codeforge.io import digest

MODES = ("edits", "shifted", "all")
WEIGHT = 0.5
TOLERANCE = 0.1


def select(rejected, chosen, mode):
    """Find block starts in the chosen answer, including the token after a deletion."""
    n = len(chosen)
    if mode not in MODES or not n:
        raise ValueError("Expected a nonempty chosen answer and a known RPO token guard")
    starts = {
        min(i, n - 1)
        for op, _, _, i, _ in SequenceMatcher(None, rejected, chosen, autojunk=False).get_opcodes()
        if op != "equal"
    }
    if not starts:
        raise ValueError("RPO token guard needs distinct answers")
    shifted = {(i + n // 2) % n for i in starts}
    positions = range(n) if mode == "all" else sorted(starts if mode == "edits" else shifted)
    return {
        "guard_positions": list(positions),
        "edit_starts": len(starts),
        "shift_overlap": len(starts & shifted),
    }


def summary(data):
    """Describe a single pass over the inputs in file order."""
    return {
        "positions_sha256": digest([r["guard_positions"] for r in data]),
        "edit_starts": sum(r["edit_starts"] for r in data),
        "shift_overlap": sum(r["shift_overlap"] for r in data),
        "positions_per_epoch": sum(len(r["guard_positions"]) for r in data),
        "weight": WEIGHT,
        "tolerance": TOLERANCE,
    }


def penalty(good, row):
    """Use teacher-forced log probabilities at exactly the same chosen positions."""
    import torch

    current = good[row["guard_positions"]]
    reference = current.new_tensor(row["guard_reference"])
    if current.shape != reference.shape:
        raise ValueError("Misaligned RPO guard reference")
    gaps = reference - current - TOLERANCE
    # Keep only a detached count until the whole optimizer batch has been scored.
    row["_guard_active"] = (gaps.detach() > 0).sum()
    return WEIGHT * torch.relu(gaps).mean()


def counts(batch, local, device, replicas):
    """Each replica observes its own rows. Count the full batch only once."""
    import torch

    values = [r.pop("_guard_active") for r in local]
    count = (
        torch.stack(values).sum() if values else torch.zeros((), device=device, dtype=torch.long)
    )
    if replicas:
        torch.distributed.all_reduce(count, op=torch.distributed.ReduceOp.SUM)
    return {
        "guard_active": int(count.item()),
        "guard_tokens": sum(len(r["guard_positions"]) for r in batch),
    }


def finish(report, history, epochs):
    """Include completed batches from a restored optimizer checkpoint."""
    if any(not 0 <= h["guard_active"] <= h["guard_tokens"] for h in history):
        raise ValueError("Invalid RPO token guard history")
    total = sum(h["guard_tokens"] for h in history)
    if total != epochs * report["positions_per_epoch"]:
        raise ValueError("Incomplete RPO token guard history")
    report.update(observed=total, active=sum(h["guard_active"] for h in history))
