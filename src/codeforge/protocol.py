"""Portable, content-bound collection settings. No paths, programs or test cases."""

import hashlib
import json
import math
import re
from pathlib import Path

from . import __version__
from .io import digest


def file_hash(path):
    sha = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            sha.update(block)
    return sha.hexdigest()


def sidecar(path):
    return Path(str(path) + ".meta.json")


def _number(value):
    return type(value) in (float, int) and math.isfinite(value)


def _validate(protocol):
    if not isinstance(protocol, dict) or set(protocol) != {
        "first_decode",
        "first_judge",
        "retry_decode",
        "retry_judge",
        "strategy",
        "conditioned_on",
    }:
        raise ValueError("Invalid collection protocol")
    if protocol["strategy"] not in (None, "none", "repair", "resample"):
        raise ValueError("Invalid collection strategy")
    marker = protocol["conditioned_on"]
    if marker is not None and (
        not isinstance(marker, str) or not re.fullmatch("[a-f0-9]{64}", marker)
    ):
        raise ValueError("Invalid first-answer fingerprint")
    for phase in ("first", "retry"):
        decode, judge = protocol[phase + "_decode"], protocol[phase + "_judge"]
        if decode is not None and (
            not isinstance(decode, dict)
            or set(decode) != {"profile", "temperature", "max_new_tokens", "seed", "version"}
            or decode["profile"] not in ("default", "coder-3b")
            or not _number(decode["temperature"])
            or decode["temperature"] < 0
            or type(decode["max_new_tokens"]) is not int
            or decode["max_new_tokens"] < 1
            or type(decode["seed"]) is not int
            or not isinstance(decode["version"], str)
            or not decode["version"].strip()
        ):
            raise ValueError("Invalid decoding settings in collection metadata")
        if judge is not None and (
            not isinstance(judge, dict)
            or set(judge) != {"image", "timeout", "workers", "version"}
            or not isinstance(judge["image"], str)
            or not judge["image"]
            or not _number(judge["timeout"])
            or judge["timeout"] <= 0
            or type(judge["workers"]) is not int
            or not 1 <= judge["workers"] <= 32
            or not isinstance(judge["version"], str)
            or not judge["version"].strip()
        ):
            raise ValueError("Invalid judge settings in collection metadata")
    return protocol


def read_protocol(path):
    """Missing means unknown. A stale or damaged sidecar is always an error."""
    meta = sidecar(path)
    if not meta.exists():
        return {}
    value = json.loads(meta.read_text(encoding="utf-8"))
    if (
        not isinstance(value, dict)
        or value.get("schema") != 1
        or value.get("sha256") != file_hash(path)
        or value.get("protocol_sha256") != digest(value.get("protocol"))
    ):
        raise ValueError(f"Collection metadata does not match {path}. Restore the original pair")
    return _validate(value.get("protocol"))


def manifest(path, protocol):
    return {
        "schema": 1,
        "sha256": file_hash(path),
        "protocol": _validate(protocol),
        "protocol_sha256": digest(protocol),
    }


def first_fingerprint(rows):
    return digest(sorted((r["id"], r["trial"], r["first"]) for r in rows))


def stage_protocol(args, judge, jobs):
    """Preserve first-pass settings through split generation, judgment and repair."""
    source = read_protocol(args.input) if getattr(args, "input", None) else {}
    frozen = getattr(args, "first_verdicts", None)
    first = read_protocol(frozen) if frozen else source
    judging = (
        None
        if judge is None
        else dict(
            image=judge.image,
            timeout=args.timeout,
            workers=getattr(args, "workers", 1),
            version=__version__,
        )
    )
    decoding = (
        None
        if args.command == "judge"
        else dict(
            profile=args.profile,
            temperature=args.temperature,
            max_new_tokens=args.max_new_tokens,
            seed=args.seed,
            version=__version__,
        )
    )
    retry = args.command in ("repair", "run")
    strategy = (
        args.strategy
        if retry
        else ("none" if args.command == "generate" else source.get("strategy"))
    )
    conditioned = (
        first_fingerprint(jobs) if args.command == "repair" else source.get("conditioned_on")
    )
    if frozen and conditioned and first_fingerprint(jobs) != conditioned:
        raise ValueError("Retries were conditioned on different first judgments or public feedback")
    return _validate(
        dict(
            first_decode=decoding
            if args.command in ("generate", "run")
            else first.get("first_decode"),
            first_judge=first.get("first_judge") if frozen or args.command == "repair" else judging,
            retry_decode=decoding if retry else source.get("retry_decode"),
            retry_judge=judging if strategy != "none" else None,
            strategy=strategy,
            conditioned_on=conditioned,
        )
    )


def checks(rows, current, before, protocols):
    """Separate budget mismatches from missing evidence and intentional contrasts."""
    missing, mismatches, notes = [], [], []
    if any(not r.get("cases_sha256") for r in rows):
        missing.append("Test fingerprints are missing")
    a, b = protocols or ({}, {})
    for protocol in (a, b):
        if protocol:
            _validate(protocol)
    for label, stats, info in (("Current", current, a), ("Baseline", before, b)):
        n, possible = stats["retries_attempted"], stats["visible_failures"]
        policy = info.get("strategy")
        if n and (policy == "none" or (policy and policy != stats["retry_strategy"])):
            mismatches.append(f"{label} retries disagree with the recorded strategy")
        if n != possible and (n or policy in ("repair", "resample")):
            mismatches.append(f"{label} retried only {n}/{possible} observable failures")
    both_possible = current["visible_failures"] and before["visible_failures"]
    if (
        both_possible and bool(current["retries_attempted"]) != bool(before["retries_attempted"])
    ) or (
        a.get("strategy")
        and b.get("strategy")
        and (a["strategy"] == "none") != (b["strategy"] == "none")
    ):
        mismatches.append(
            "Unequal retry opportunities. Final success includes an extra chance for one run"
        )
    if current["retries_attempted"] and before["retries_attempted"]:
        if current["retry_strategy"] != before["retry_strategy"]:
            notes.append("Retry strategies differ. This measures a policy change")
        if "mixed" in (current["retry_strategy"], before["retry_strategy"]):
            mismatches.append("Mixed retry strategies within a run")
    phases = ["first"]
    if current["retries_attempted"] and before["retries_attempted"]:
        phases.append("retry")
    for phase in phases:
        for field, name in (("decode", "decoding"), ("judge", "judge")):
            key = phase + "_" + field
            x, y = a.get(key), b.get(key)
            title = f"{phase.title()} {name}"
            if not x or not y:
                missing.append(title + " settings are missing")
            elif x != y:
                fields = ", ".join(k for k in sorted(x) if x[k] != y[k])
                mismatches.append(f"{title} settings differ ({fields})")
    return {
        "status": "mismatch" if mismatches else ("unverified" if missing else "matched"),
        "warnings": mismatches + missing,
        "notes": notes,
    }
