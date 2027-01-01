"""Two failures against one verified solution, without ranking failures against each other."""

import math

import torch
from torch.nn import functional as F


def reduce_margins(margins, beta, mode):
    """Return one preference loss per prompt. The last axis indexes its two negatives."""
    if margins.ndim < 1 or margins.shape[-1] != 2:
        raise ValueError("Expected exactly two reference-adjusted margins per prompt")
    costs = -beta * margins
    if mode == "mean":
        return F.softplus(costs).mean(dim=-1)
    if mode == "joint":
        # The two incorrect programs share one unit of mass. When the margins
        # agree, the value and total gradient match ordinary two-way DPO.
        return F.softplus(torch.logsumexp(costs, dim=-1) - math.log(2.0))
    raise ValueError("Unknown paired negative reduction")


def objective(good, bad, alt, row, args):
    """Reuse one chosen forward and apply the RPO anchor once per prompt."""
    chosen = good.sum()
    margins = torch.stack(
        [
            chosen - bad.sum() - row["reference"],
            chosen - alt.sum() - row["reference_alt"],
        ]
    )
    value = reduce_margins(margins, args.beta, args.paired_negatives)
    if args.preference_loss == "rpo":
        if "anchor_prefix" in row:
            return value  # The replay forward supplies the full auxiliary term.
        return value - args.rpo_alpha * good.mean()
    if args.preference_loss != "dpo":
        raise ValueError("Paired negatives need DPO or RPO")
    return value
