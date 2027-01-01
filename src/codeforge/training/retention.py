"""Supervise first answers and corrections while tracking drift from a frozen base."""

import math

LOSSES = ("ce", "dft")
POSITIONS = ("prefix", "uniform")
DEFAULT_COUNT = 16


def settings(method, loss, weight, count, mode, *, adapter=False, context=None):
    """Keep command-line and experiment validation independent of ML packages."""
    if all(v is None for v in (loss, weight, count, mode)):
        return
    if method != "sft" or loss not in (None, *LOSSES):
        raise ValueError("SFT loss options require SFT and a supported loss")
    if context is not None and (loss == "dft" or weight is not None):
        raise ValueError("Matched SFT contexts use plain cross-entropy")
    if weight is None:
        if mode is not None or count is not None:
            raise ValueError("Choose --first-kl before setting its positions")
        return
    if adapter:
        raise ValueError("First-answer KL requires a fresh LoRA on the frozen base")
    if type(weight) not in (float, int) or not 0 < weight <= 1e100 or not math.isfinite(weight):
        raise ValueError("Use a positive finite --first-kl weight")
    if count is not None and (type(count) is not int or count < 1):
        raise ValueError("Use a positive number of --first-kl-tokens")
    if mode not in (None, *POSITIONS):
        raise ValueError("Unknown --first-kl-mode")


def positions(length, count, mode):
    """Zero-based indices among the supervised target tokens, never prompt or padding."""
    size = min(length, count)
    if size < 1 or mode not in POSITIONS:
        raise ValueError("Invalid answer length or KL positions")
    if size == 1 or mode == "prefix":
        return list(range(size))
    return [i * (length - 1) // (size - 1) for i in range(size)]


def weighted_nll(nll, loss):
    """DFT scales the gradient by the detached current probability of the label."""
    if loss == "dft":
        return nll * (-nll.detach()).exp()
    if loss not in (None, "ce"):
        raise ValueError("Unknown SFT loss")
    return nll


def references(model, group, forward):
    """Use the student's full microbatch layout. Retain only the selected rows."""
    import torch

    if not any("kl_positions" in row for row in group):
        return [None] * len(group)
    with torch.no_grad(), model.disable_adapter():
        scores = forward(model, group)
        return [
            logits[row["kl_positions"]].float().log_softmax(-1) if "kl_positions" in row else None
            for logits, row in zip(scores, group)
        ]


def penalty(logits, reference, row):
    """Mean forward KL at the same teacher-forced positions under both models."""
    import torch

    active = logits[row["kl_positions"]].float().log_softmax(-1)
    if active.shape != reference.shape or reference.requires_grad:
        raise ValueError("Expected aligned, frozen reference distributions")
    # Sum q - p + p log(p/q). Every summand is nonnegative. expm1
    # retains the small differences near the starting policy. For large
    # q/p use q directly so that exp(log(q/p)) cannot overflow.
    delta = active - reference
    p = reference.exp()
    parts = torch.where(
        delta <= 1,
        p * (torch.expm1(delta.clamp_max(1)) - delta),
        active.exp() - p * (1 + delta),
    )
    value = parts.sum(dim=-1).mean()
    row["_kl"] = value.detach()
    return value


def counts(batch, local, device, replicas, forwards):
    """Report the unweighted sum of row-mean KL values across all workers."""
    import torch

    values = [row.pop("_kl") for row in local if "kl_positions" in row]
    total = torch.stack(values).sum() if values else torch.zeros((), device=device)
    info = torch.stack([total, total.new_tensor(forwards)])
    if replicas:
        torch.distributed.all_reduce(info, op=torch.distributed.ReduceOp.SUM)
    amount, passes = info.tolist()
    return {
        "reference_forwards": int(passes),
        "kl_rows": sum("kl_positions" in r for r in batch),
        "kl_positions": sum(len(r.get("kl_positions", ())) for r in batch),
        "kl_sum": amount,
    }


def summary(rows):
    return {
        "rows_per_epoch": sum("kl_positions" in r for r in rows),
        "positions_per_epoch": sum(len(r.get("kl_positions", ())) for r in rows),
    }


def finish(report, history, epochs):
    """Validate full counts including batches restored from optimizer checkpoints."""
    for step in history:
        if not (
            all(type(step[k]) is int for k in ("reference_forwards", "kl_rows", "kl_positions"))
            and 0 <= step["reference_forwards"] <= step["kl_rows"] <= step["kl_positions"]
            and (step["reference_forwards"] > 0) == (step["kl_rows"] > 0)
            and (step["kl_rows"] > 0) == (step["kl_positions"] > 0)
            and math.isfinite(step["kl_sum"])
            and step["kl_sum"] >= 0
            and (step["kl_rows"] > 0 or step["kl_sum"] == 0)
        ):
            raise ValueError("Invalid first-answer KL history")
    for key in ("rows", "positions"):
        if sum(r["kl_" + key] for r in history) != epochs * report[key + "_per_epoch"]:
            raise ValueError("Incomplete first-answer KL history")
    report["reference_forwards"] = sum(r["reference_forwards"] for r in history)
    report["mean_kl"] = math.fsum(r["kl_sum"] for r in history) / (
        report["rows_per_epoch"] * epochs
    )
