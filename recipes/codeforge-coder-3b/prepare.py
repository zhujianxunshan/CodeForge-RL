"""Convert previously verified training exports to CodeForge JSONL. No code execution."""

import argparse
import gzip
import hashlib
import json
import tempfile
from collections import Counter
from pathlib import Path

from codeforge.build import _signature
from codeforge.io import case_digest, dump, identities, load_tasks, validate_tasks

# Missing split tags are accepted only for the archived inputs with these exact digests.
ARCHIVE = {
    "sft": "6dd770246b21b6dc1d366d84d07fa638b67511203683be627637fbe43846697f",
    "grpo": "257b7a95c263a4f9c7004dc6fbcf385ea995a0f91611cea195012e4a730cb671",
    "tasks": "de83900c3720d5c2ecdc5edeb261398ea7075304259cb6d1ba9f4daab94b8657",
    "dpo": "c95a85c14d019c284b99cf0f1d2d9c5a902cb82981838ddc17e41b6dedc81c8b",
    "evidence": "647aab266bc110e6f103f286d6e7e8229a5110061e311f62a124c97807fd3e28",
}
ORIGINS = ("student-self", "student-repairs-submission", "archived")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read(path, key):
    raw = path.read_bytes()
    checksum = sha(raw)
    if raw.startswith(b"\x1f\x8b"):
        raw = gzip.decompress(raw)
    rows = [json.loads(line) for line in raw.decode("utf-8").split("\n") if line.strip()]
    if not rows:
        raise ValueError(f"Empty {key} input")
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Expected JSON objects")
        if checksum == ARCHIVE[key]:
            row.setdefault("split", "train")
        if row.get("split") != "train":
            raise ValueError(f"{key} must have an explicit training split")
    return rows, checksum


def pair_evidence(pairs, proofs, *, archived=False):
    """Check program hashes, recorded verdicts, original generation lengths and uniqueness."""
    if len(proofs) != len(pairs):
        raise ValueError("One evidence record is required per DPO pair")
    seen, parsed = set(), set()
    for r, evidence in zip(pairs, proofs):
        if r["id"] != evidence["id"] or sha(r["problem"].encode()) != evidence["problem_sha"]:
            raise ValueError("Pair evidence belongs to a different problem")
        if r.get("cases_sha256") != evidence.get("cases_sha256"):
            raise ValueError("Pair evidence has a different or missing case fingerprint")
        lengths = []
        for key, status in (("target", "pass"), ("rejected", "wrong_answer")):
            item = evidence[key]
            signature = _signature(r[key])
            # The exact legacy files used a Python version with a different AST dump.
            # Always check uniqueness again with the current parser.
            if not signature or signature[0] in parsed:
                raise ValueError("Invalid or duplicate DPO program")
            if not archived and signature[0].hex() != item.get("ast_sha"):
                raise ValueError("DPO syntax digest mismatch. Use the selector's Python version")
            parsed.add(signature[0])
            if (
                item["status"] != status
                or type(item["public_ok"]) is not bool
                or type(item.get("confirmed")) is not bool
                or (key == "target" and not item["public_ok"])
                or ((key == "target" or not item["public_ok"]) and item["confirmed"] is not True)
                or item["code_sha"] != sha(r[key].encode())
                or item["ast_sha"] in seen
                or type(item["tokens_out"]) is not int
                or not 1 <= item["tokens_out"] <= 768
                or (
                    key + "_tokens" in r
                    and (
                        type(r[key + "_tokens"]) is not int
                        or r[key + "_tokens"] != item["tokens_out"]
                    )
                )
            ):
                raise ValueError("Invalid or reused DPO evidence")
            lengths.append(item["tokens_out"])
            seen.add(item["ast_sha"])
        if max(lengths) * 5 > 7 * min(lengths):
            raise ValueError("DPO completion length ratio exceeds 1.4")
    return sum(r["rejected"]["public_ok"] for r in proofs)


def training_rows(rows, method):
    fields = {
        "sft": ("code", "feedback", "target"),
        "grpo": ("code", "feedback"),
        "dpo": ("target", "rejected"),
    }[method]
    out = []
    seen = set()
    kind = "first" if method == "dpo" else "repair"
    for r in rows:
        names = ("id", "problem", *fields)
        if any(not isinstance(r.get(k), str) or not r[k].strip() for k in names):
            raise ValueError(f"Missing {method} field")
        if r.get("kind", kind) != kind or r.get("split") != "train":
            raise ValueError(f"Unexpected {method} input type or split")
        if method == "dpo":
            key = (r["id"], r["target"], r["rejected"])
            if r["target"].strip() == r["rejected"].strip():
                raise ValueError("Identical preference answers")
        elif method == "sft":
            key = (r["problem"], r["code"])
            if r["target"].strip() == r["code"].strip():
                raise ValueError("A repair must change the failed program")
        else:
            key = r["id"]
        if key in seen:
            raise ValueError(f"Duplicate {method} input")
        seen.add(key)
        entry = dict({k: r[k] for k in names}, kind=kind, split="train")
        if "cases_sha256" in r:
            entry["cases_sha256"] = r["cases_sha256"]
        out.append(entry)
    identities(out)
    return out


def grpo_tasks(cases, states, extra_rows=()):
    """Validate all matching tasks, but require a catalog entry only for GRPO."""
    required = {r["id"] for r in states}
    lookup = {r["id"]: r["problem"] for r in (*extra_rows, *states)}
    result = {}
    for source in cases:
        if source.get("split") != "train":
            raise ValueError("GRPO requires training cases")
        key = source["id"]
        if key not in lookup:
            continue
        if key in result or source.get("float", False) or source.get("extra"):
            raise ValueError("Provide unique exact-output tasks with all training checks included")
        if source.get("problem", lookup[key]) != lookup[key]:
            raise ValueError("GRPO case problem mismatch")
        task = {
            k: source[k]
            for k in ("id", "public", "hidden", "casefold", "output_kib", "cases_sha256")
            if k in source
        }
        result[key] = dict(task, problem=lookup[key], split="train")
    if not required.issubset(result):
        raise ValueError("Missing GRPO training cases")
    return validate_tasks(list(result.values()))


def convert(paths, output, heldout=None, *, strict_cases=False):
    inputs, hashes = {}, {}
    for key, path in paths.items():
        inputs[key], hashes[key] = read(path, key)
    data = {k: training_rows(inputs[k], k) for k in ("sft", "grpo", "dpo")}
    identity_rows = [r for rows in data.values() for r in rows]
    catalog = grpo_tasks(inputs["tasks"], data["grpo"], identity_rows)
    cases = {r["id"]: case_digest(r) for r in catalog}
    provenance = {}
    for method in ("grpo", "sft", "dpo"):
        counts = dict(catalog_matched=0, fingerprint_only=0, unrecorded=0)
        for row in data[method]:
            claimed = row.get("cases_sha256")
            actual = cases.get(row["id"])
            if not claimed:
                counts["unrecorded"] += 1
            elif not actual:
                counts["fingerprint_only"] += 1
            elif claimed != actual:
                raise ValueError(
                    f"{method.upper()} cases differ from the original judged failure or answer"
                )
            else:
                counts["catalog_matched"] += 1
        if strict_cases and counts["catalog_matched"] != len(data[method]):
            raise ValueError(
                f"--strict-cases requires a judged fingerprint and matching catalog for every {method} row"
            )
        provenance[method] = counts
    if heldout:
        held = load_tasks(heldout)
        if any(r["split"] == "train" for r in held):
            raise ValueError("Expected a dev/test-only holdout")
        identity_rows.extend(held)
    identities(identity_rows)
    origins = Counter(r.get("origin", "unspecified") for r in inputs["sft"])
    if not set(origins).issubset((*ORIGINS, "unspecified")):
        raise ValueError("Unknown SFT source")
    stats = {
        "input_sha256": hashes,
        "origins": dict(origins),
        "training_tasks": len({r["id"] for rows in data.values() for r in rows}),
        "rows": {k: len(v) for k, v in data.items()},
        "tasks": {k: len({r["id"] for r in v}) for k, v in data.items()},
        "verified_generation_lengths": False,
        "case_provenance": provenance,
    }
    if "evidence" in inputs:
        original = all(hashes[k] == ARCHIVE[k] for k in ("dpo", "evidence"))
        stats["hidden_only_negatives"] = pair_evidence(
            inputs["dpo"], inputs["evidence"], archived=original
        )
        stats["verified_generation_lengths"] = True
    if hashes == ARCHIVE and (
        stats["rows"] != {"sft": 8192, "grpo": 384, "dpo": 2048}
        or [origins[k] for k in ORIGINS] != [2048, 2048, 4096]
        or stats["tasks"]["dpo"] != 501
        or stats["hidden_only_negatives"] != 196
    ):
        raise ValueError("Archived distribution mismatch")
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "data"
        stage.mkdir(mode=0o700)
        taskfile = stage / "tasks.jsonl"
        state_ids = {r["id"] for r in data["grpo"]}
        dump(taskfile, [t for t in catalog if t["id"] in state_ids], lines=True)
        # Bind legacy GRPO rollouts to the supplied cases for future training.
        # This does not authenticate their original judgments.
        for r in data["grpo"]:
            r["cases_sha256"] = cases[r["id"]]
        for k, v in data.items():
            dump(stage / (k + ".jsonl"), v, lines=True)
        dump(stage / "audit.json", stats)
        stage.rename(output)
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ARCHIVE:
        parser.add_argument("--" + key, type=Path, required=key != "evidence")
    parser.add_argument(
        "--heldout", type=Path, help="Optional dev/test catalog for exact overlap checks"
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--strict-cases",
        action="store_true",
        help="Require a matching training catalog and recorded case hash for every selected row",
    )
    args = parser.parse_args()
    paths = {k: getattr(args, k) for k in ARCHIVE if getattr(args, k)}
    print(
        json.dumps(convert(paths, args.out, args.heldout, strict_cases=args.strict_cases), indent=2)
    )


if __name__ == "__main__":
    main()
