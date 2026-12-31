"""Import offline SFT or preference labels without running submitted programs."""

import os
import re
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from .import_data import _get, _json, _rows
from .io import case_digest, digest, dump, load_tasks
from .prompts import extract

_FIELDS = {"id", "split", "problem", "kind", "target", "rejected", "code", "feedback"}


def add_arguments(parser):
    parser.add_argument(
        "--input",
        type=Path,
        action="append",
        required=True,
        help="Local records. Repeat for shards",
    )
    parser.add_argument("--method", choices=("sft", "dpo"), required=True)
    parser.add_argument(
        "--mapping", type=Path, help="JSON mapping from training fields to source paths"
    )
    parser.add_argument(
        "--tasks", type=Path, help="Join against an existing local training catalog"
    )
    parser.add_argument(
        "--assume-train",
        action="store_true",
        help="Allow records missing the split column in a training-only file",
    )
    parser.add_argument("--out", type=Path, required=True, help="New private training JSONL")


def _paths(args):
    paths = _json(args.mapping.read_text(encoding="utf-8-sig")) if args.mapping else {}
    if not isinstance(paths, dict) or set(paths) - _FIELDS:
        raise ValueError("Expected a JSON mapping with known training fields")
    if args.method == "sft" and "rejected" in paths:
        raise ValueError("Use --method dpo for a rejected program")
    for path in paths.values():
        if not isinstance(path, str) or any(not key.strip() for key in path.split(".")):
            raise ValueError("Use nonempty dot-separated field paths")
    if any(key != "split" and path == "split" for key, path in paths.items()):
        raise ValueError("Do not remap the split column to another field")
    if len(set(paths.values())) != len(paths):
        raise ValueError("Map distinct paths to each training field")
    return paths


def _program(value):
    # Preserve indentation and trailing newlines when reading raw Python.
    if isinstance(value, str) and "```" not in value:
        if not value.strip() or "\x00" in value or len(value.encode()) > 131072:
            raise ValueError("Empty or oversized program")
        return value
    return extract(value)


def _source(raw, paths, assume_train, method):
    if not isinstance(raw, dict):
        raise ValueError("Expected an object for every training example")
    src = {
        key: _get(raw, paths.get(key, key))
        for key in sorted(_FIELDS)
        if (key in paths or (key in raw and key not in paths.values()))
        and (key != "rejected" or method == "dpo")
    }
    if "split" not in src and not assume_train:
        raise ValueError("Missing split. Use --assume-train only for a training-only source")
    if src.get("split", "train") != "train" or raw.get("split", "train") != "train":
        raise ValueError("Expected only training records")
    if raw.get("fn_name") is not None:
        raise ValueError("Function-call tasks are unsupported")
    text = src.get("problem")
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Expected a problem statement")
    name = src["id"] if "id" in src else "problem-" + digest(text)
    if type(name) is int:
        name = str(name)
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Expected a stable string or integer ID")
    kind = src.get("kind", "repair" if src.get("feedback") else "first")
    if kind not in ("first", "repair") or raw.get("kind", kind) != kind:
        raise ValueError("Expected a consistent first or repair kind")
    result = dict(id=name.strip(), problem=text, kind=kind, split="train")
    if kind == "repair":
        public = raw.get("public_ok", False)
        if public is not False and public not in ("false", "False"):
            raise ValueError("A repair must follow an observable public failure")
        feedback = src.get("feedback")
        if not isinstance(feedback, str) or not feedback.strip():
            raise ValueError("A repair needs nonempty public feedback")
        result.update(code=_program(src.get("code")), feedback=feedback)
    elif any(src.get(key) not in (None, "") for key in ("code", "feedback")):
        raise ValueError("Unexpected failed program or feedback on a first-answer record")
    result["target"] = _program(src.get("target"))
    if method == "dpo":
        result["rejected"] = _program(src.get("rejected"))
        if result["target"].strip() == result["rejected"].strip():
            raise ValueError("Identical positive and negative programs")
    if "cases_sha256" in raw:
        sha = raw["cases_sha256"]
        if not isinstance(sha, str) or not re.fullmatch("[0-9a-f]{64}", sha):
            raise ValueError("Invalid cases_sha256")
        result["cases_sha256"] = sha
    return result


def _join(row, catalog):
    task = catalog.get(row["id"])
    if not task or task["split"] != "train" or task["problem"] != row["problem"]:
        raise ValueError("ID or problem does not match a training task")
    expected = case_digest(task)
    if row.setdefault("cases_sha256", expected) != expected:
        raise ValueError("Mismatched test fingerprint")


def run(args):
    if args.out.exists() or args.out.is_symlink():
        raise FileExistsError("Output already exists")
    paths = _paths(args)
    catalog = {r["id"]: r for r in load_tasks(args.tasks)} if args.tasks else None
    identities, labels, seen = {}, {}, set()
    counts = Counter(first=0, repair=0, duplicates=0)

    def records():
        for path in args.input:
            number = 0
            for number, raw in enumerate(_rows(path), 1):
                try:
                    row = _source(raw, paths, args.assume_train, args.method)
                    if catalog is not None:
                        _join(row, catalog)
                    name = row["id"]
                    fingerprint = digest(row["problem"]), row.get("cases_sha256")
                    if identities.setdefault(name, fingerprint) != fingerprint:
                        raise ValueError("Conflicting task identity")
                    signature = digest(row)
                    if signature in seen:
                        counts["duplicates"] += 1
                        continue
                    if args.method == "dpo":
                        for role in ("target", "rejected"):
                            key = name, digest(row[role].strip())
                            if labels.setdefault(key, role) != role:
                                raise ValueError("Same program labeled both positive and negative")
                    seen.add(signature)
                    counts[row["kind"]] += 1
                    yield row
                except ValueError as exc:
                    raise ValueError(f"{path}, record {number} — {exc}") from exc
            if not number:
                raise ValueError(f"Empty input file {path}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out.parent) as tmp:
        temp = Path(tmp) / "train.jsonl"
        dump(temp, records(), lines=True)
        temp.chmod(0o600)
        os.link(temp, args.out)
    return {
        "out": str(args.out),
        "method": args.method,
        "tasks": len(identities),
        "rows": len(seen),
        "catalog_checked": catalog is not None,
        "execution_verified": False,
        **counts,
    }
