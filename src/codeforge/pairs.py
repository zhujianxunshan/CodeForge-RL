"""Vary the prompt without changing the two programs in a preference comparison."""

from collections import defaultdict

from .io import digest, identities, validate

PROMPT_CONTEXTS = ("first", "mixed", "public")
RETRY_CONTEXTS = ("copy", "observed")
DPO_CONTEXTS = (*PROMPT_CONTEXTS, *RETRY_CONTEXTS)


def contextual_pairs(pairs, attempts, context):
    """Reframe eligible first-answer pairs as preferences against copying the bug.

    The chosen program is still a passing first answer. This does not assert the
    model generated it with feedback. Conflicting verdicts never supply a prompt.
    """
    if context not in PROMPT_CONTEXTS:
        raise ValueError("dpo_context must be first, mixed or public")
    pairs = list(pairs)
    if not pairs:
        return []
    for pair in pairs:
        if pair.get("split") != "train" or pair.get("kind") != "first":
            raise ValueError("Expected original first-answer training pairs")
        if (
            not all(
                isinstance(pair.get(k), str) and pair[k].strip() for k in ("target", "rejected")
            )
            or pair["target"].strip() == pair["rejected"].strip()
        ):
            raise ValueError("Expected two different, nonempty preference answers")
    if context == "first":
        return pairs

    attempts = [row for row in validate(list(attempts)) if row["split"] == "train"]
    identities([*pairs, *attempts])
    verdicts = defaultdict(set)
    for row in attempts:
        first = row["first"]
        verdicts[row["id"], first["code"]].add(
            (first["status"], first["public_ok"], first["feedback"])
        )

    eligible = defaultdict(list)
    feedback = {}
    for i, pair in enumerate(pairs):
        key = pair["id"], pair["rejected"]
        if not verdicts.get(key):
            raise ValueError("Missing first verdict for a rejected training program")
        if len(verdicts[key]) == 1:
            ((status, public_ok, message),) = verdicts[key]
            if status == "wrong_answer" and not public_ok and message.strip():
                eligible[pair["id"]].append(i)
                feedback[i] = message

    # Alternating the extra slot for odd-sized tasks gives floor(N/2)
    # across eligible pairs, and a per-task difference of at most one.
    selected = set()
    offset = 1
    for task, indices in sorted(eligible.items()):
        if context == "mixed":
            indices.sort(key=lambda i: digest([task, pairs[i]["target"], pairs[i]["rejected"]]))
            selected.update(indices[offset::2])
            offset = (offset + len(indices)) % 2
        else:
            selected.update(indices)
    return [
        dict(pair, kind="repair", code=pair["rejected"], feedback=feedback[i])
        if i in selected
        else pair
        for i, pair in enumerate(pairs)
    ]


def witnessed_pair(pair, row, context):
    """Keep the verified positive. Change only a witnessed negative, or fall back to first."""
    if context not in RETRY_CONTEXTS:
        raise ValueError("Expected copy or observed for a witnessed retry")
    identities([pair, row])
    validate([row])
    first = row["first"]
    if (
        pair["id"] != row["id"]
        or row["split"] != "train"
        or pair["kind"] != "first"
        or pair["rejected"] != first["code"]
        or pair["target"].strip() == first["code"].strip()
    ):
        raise ValueError("Expect a matching training pair and first attempt")
    retry = row.get("repair")
    if (
        first["public_ok"]
        or first["status"] != "wrong_answer"
        or not first["feedback"].strip()
        or not retry
        or row.get("retry_strategy", "repair") != "repair"
        or retry["status"] != "wrong_answer"
        or retry["code"].strip() in (first["code"].strip(), pair["target"].strip())
    ):
        return pair
    return dict(
        pair,
        kind="repair",
        code=first["code"],
        feedback=first["feedback"],
        rejected=first["code"] if context == "copy" else retry["code"],
    )
