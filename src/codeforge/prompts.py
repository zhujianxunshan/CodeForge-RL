"""Use the same user messages for local generation and training."""

import re


def plain_prefix(tokenizer, message):
    """Use one explicit BOS when provided, with no chat roles or trailing EOS."""
    ids = tokenizer.encode(message.rstrip() + "\n\n", add_special_tokens=False)
    bos = tokenizer.bos_token_id
    return ids if bos is None else [bos, *ids]


def prompt(row):
    common = (
        "Write a complete Python 3 program. Read standard input and write "
        "standard output. Use only the standard library. Reply with a single "
        "Python code block and no commentary.\n\n"
    )
    kind = row.get("kind", "repair")
    if kind == "first":
        return "Solve this programming problem. " + common + row["problem"]
    if kind == "rewrite":
        return (
            "Solve this programming problem again from scratch. "
            + common
            + row["problem"]
            + "\n\nPublic execution feedback\n"
            + row["feedback"]
        )
    if kind != "repair":
        raise ValueError("Expected a first, repair or rewrite prompt")
    return (
        "Fix this failed submission. "
        + common
        + row["problem"]
        + "\n\nFailed submission\n```python\n"
        + row["code"]
        + "\n```\n\nPublic execution feedback\n"
        + row["feedback"]
    )


def extract(response):
    """Accept a single completed Python fence or a plain source file."""
    if not isinstance(response, str):
        raise ValueError("Expected model text")
    code = response.strip()
    if "```" in code:
        found = re.fullmatch(
            r"```(?:python3?|py)?[ \t]*\r?\n(.*?)\r?\n[ \t]*```", code, re.DOTALL | re.IGNORECASE
        )
        if not found or "```" in found[1]:
            raise ValueError("Expected one complete Python code block")
        code = found[1].rstrip()
    if not code or "\x00" in code or len(code.encode()) > 131072:
        raise ValueError("Empty or oversized program")
    return code
