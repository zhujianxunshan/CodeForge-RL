"""Cross-check two judge runs and export train-only first answers and failure states."""

import argparse
from collections import Counter
from pathlib import Path

from codeforge.build import _signature
from codeforge.io import dump, read_jsonl, validate
from codeforge.pipeline import eligible


def _index(rows):
    result = {}
    for row in rows:
        key = row.get("id"), row.get("trial")
        if not isinstance(key[0], str) or type(key[1]) is not int or key[1] < 0 or key in result:
            raise ValueError("Invalid or duplicate prediction key")
        result[key] = row
    return result


def pools(predictions, original, repeat, *, self_repairs=False):
    """Keep first-answer token counts from decoding and verdicts from independent checks."""
    raw, a, b = _index(predictions), _index(validate(original)), _index(validate(repeat))
    if not raw.keys() == a.keys() == b.keys():
        raise ValueError("All three inputs must cover the same trial keys")
    first, states, repairs = [], {}, {}
    dropped = Counter()
    for key in sorted(raw):
        item, x, y = raw[key], a[key], b[key]
        if (
            x["split"] != "train"
            or y["split"] != "train"
            or not x.get("cases_sha256")
            or x.get("cases_sha256") != y.get("cases_sha256")
            or x["problem"] != y["problem"]
            or any(k in item and item[k] != x[k] for k in ("problem", "split", "cases_sha256"))
        ):
            raise ValueError("Training identity, split or case fingerprint mismatch")
        result = x["first"]
        if item.get("first") != result["code"] or y["first"]["code"] != result["code"]:
            raise ValueError("Judgments must refer to the same generated first program")
        if result != y["first"]:
            dropped["unstable_first"] += 1
            continue
        if (
            item.get("stop") not in ("fence", "eos")
            or type(item.get("tokens_out")) is not int
            or not 1 <= item["tokens_out"] <= 768
            or result["status"] == "invalid"
        ):
            dropped["incomplete_or_unmeasured"] += 1
            continue
        description = dict(
            id=x["id"],
            problem=x["problem"],
            split="train",
            verified=True,
            cases_sha256=x["cases_sha256"],
        )
        if result["status"] in ("pass", "wrong_answer") and _signature(result["code"]):
            first.append(
                dict(
                    description,
                    kind="first",
                    code=result["code"],
                    tokens_out=item["tokens_out"],
                    status=result["status"],
                    public_ok=result["public_ok"],
                    checks=2,
                )
            )
        else:
            dropped["excluded_from_preferences"] += 1
        if not eligible(result) or not result["feedback"].strip():
            continue
        state = dict(description, kind="repair", code=result["code"], feedback=result["feedback"])
        states.setdefault(x["id"], state)
        if self_repairs and x.get("repair") is not None:
            retry = x["repair"]
            if (
                x.get("retry_strategy", "repair") != "repair"
                or y.get("retry_strategy", "repair") != "repair"
                or retry != y.get("repair")
                or retry["status"] != "pass"
                or retry["code"].strip() == result["code"].strip()
                or not _signature(retry["code"])
            ):
                dropped["unverified_or_nonrepair"] += 1
                continue
            repairs.setdefault(
                (x["problem"], result["code"].strip()),
                dict(state, target=retry["code"], origin="student-self"),
            )
    return {"first": first, "states": list(states.values()), "self": list(repairs.values())}, dict(
        dropped
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("raw", "original", "repeat", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument(
        "--self-repairs",
        action="store_true",
        help="Also export successful self-repairs if both attempts used the same model",
    )
    args = parser.parse_args()
    if args.original.samefile(args.repeat):
        parser.error("Provide two independently scored trajectory files")
    datasets, counts = pools(
        *(read_jsonl(p) for p in (args.raw, args.original, args.repeat)),
        self_repairs=args.self_repairs,
    )
    args.out.mkdir(parents=True, exist_ok=False, mode=0o700)
    for name, rows in datasets.items():
        dump(args.out / (name + ".jsonl"), rows, lines=True)
    summary = {"rows": {k: len(v) for k, v in datasets.items()}, "filtered": counts}
    dump(args.out / "summary.json", summary)
    print(summary)


if __name__ == "__main__":
    main()
