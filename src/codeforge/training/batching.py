"""Token-budgeted microbatches for teacher-forced code and preference training."""

import inspect

import torch


def groups(rows, budget):
    """Group only within an optimizer batch. Never truncate a large example."""

    def width(row):
        return len(row["prefix"]) - 1 + max(len(row["target"]), len(row.get("rejected", ())))

    group = []
    for row in sorted(rows, key=width):
        branches = 2 if "rejected" in row else 1
        if group and branches * (len(group) + 1) * width(row) > budget:
            yield group
            group = []
        group.append(row)
    if group:
        yield group


def forward_parameters(model):
    """Inspect the causal LM rather than an adapter wrapper, when present."""
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    return inspect.signature(base.forward).parameters


def scores(model, rows):
    """Left-pad to align the final answer tokens and skip projecting distant prefixes."""
    pairs = "rejected" in rows[0]
    names = ("target", "rejected") if pairs else ("target",)
    examples = [(r["prefix"], r[k]) for r in rows for k in names]
    inputs = [prefix + answer[:-1] for prefix, answer in examples]
    width = max(map(len, inputs))
    keep = max(len(answer) for _, answer in examples)
    ids = [[0] * (width - len(row)) + row for row in inputs]
    mask = [[0] * (width - len(row)) + [1] * len(row) for row in inputs]
    mask = torch.tensor(mask, device=model.device)
    params = forward_parameters(model)
    if "position_ids" not in params:
        raise ValueError("Microbatching needs explicit position_ids. Omit --micro-batch-tokens")
    kwargs = {"position_ids": (mask.cumsum(-1) - 1).clamp_min(0)}
    for key in ("logits_to_keep", "num_logits_to_keep"):
        if key in params:
            kwargs[key] = keep
            break
    output = model(
        input_ids=torch.tensor(ids, device=model.device),
        attention_mask=mask,
        use_cache=False,
        **kwargs,
    )
    return [output.logits[i, -len(answer) :].float() for i, (_, answer) in enumerate(examples)]
