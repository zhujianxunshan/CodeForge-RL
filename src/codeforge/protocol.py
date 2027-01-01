"""Portable, content-bound collection settings. No paths, programs or test cases."""

import hashlib
import json
import math
import re
from pathlib import Path

from . import __version__, coder, function_tasks
from .io import RETRY_STRATEGIES, digest


def file_hash(path):
    sha = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            sha.update(block)
    return sha.hexdigest()


def sidecar(path):
    return Path(str(path) + ".meta.json")


def _number(value):
    return type(value) in (float, int) and abs(value) < 1e100 and math.isfinite(value)


def _adapter(path):
    if path is None:
        return None
    return {
        "config": file_hash(path / "adapter_config.json"),
        "weights": file_hash(path / "adapter_model.safetensors"),
    }


def _adapter_hashes(value):
    return value is None or (
        isinstance(value, dict)
        and set(value) == {"config", "weights"}
        and all(isinstance(v, str) and re.fullmatch("[a-f0-9]{64}", v) for v in value.values())
    )


def _batch(value):
    return (
        isinstance(value, dict)
        and set(value) - {"plan_sha256", "devices"}
        == {
            "schedule",
            "trials",
            "batch",
            "token_budget",
            "device",
            "dtype",
            "base_files_sha256",
            "transformers",
            "torch",
        }
        and value["schedule"] in ("greedy", "greedy-then-sample", "sample")
        and (
            "plan_sha256" not in value
            or (
                isinstance(value["plan_sha256"], str)
                and re.fullmatch("[a-f0-9]{64}", value["plan_sha256"])
            )
        )
        and all(type(value[k]) is int and value[k] > 0 for k in ("trials", "batch", "token_budget"))
        and value["device"] in ("cpu", "cuda")
        and ("devices" not in value or (type(value["devices"]) is int and value["devices"] > 1))
        and all(
            isinstance(value[k], str) and value[k]
            for k in ("dtype", "base_files_sha256", "transformers", "torch")
        )
        and re.fullmatch("[a-f0-9]{64}", value["base_files_sha256"])
    )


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
    if protocol["strategy"] not in (None, "none", *RETRY_STRATEGIES):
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
            or set(decode) - {"batch", "lora", "task_format"}
            != {"profile", "temperature", "max_new_tokens", "seed", "version"}
            or (
                "task_format" in decode
                and (
                    decode["task_format"] != function_tasks.FORMAT
                    or phase != "first"
                    or protocol["strategy"] != "none"
                )
            )
            or ("batch" in decode and not _batch(decode["batch"]))
            or not _adapter_hashes(decode.get("lora"))
            or decode["profile"]
            not in (
                *coder.PROFILES,
                "coder-7b-teacher",
                "coder-7b-reference",
            )
            or (
                decode["profile"] == "coder-7b-reference"
                and (
                    decode.get("lora", "") is not None
                    or decode["temperature"] != 0
                    or decode.get("batch", {}).get("trials") != 1
                )
            )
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


def feedback_fingerprint(rows):
    """Allowlisted prompt fields shared with a separate batched generation host."""
    return digest(
        sorted(
            (r["id"], r["trial"], r["problem"], r["split"], r["code"], r["feedback"]) for r in rows
        )
    )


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
            lora=_adapter(getattr(args, "adapter", None)),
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
    if (source.get("retry_decode") or {}).get("batch"):
        if not frozen or not conditioned:
            raise ValueError(
                "Batched repairs need --first-verdicts and a public feedback fingerprint"
            )
        queries = [
            dict(r, code=r["first"]["code"], feedback=r["first"]["feedback"])
            for r in jobs
            if r.get("repair") is not None
        ]
        if feedback_fingerprint(queries) != conditioned:
            raise ValueError("Batched repair inputs differ from frozen public feedback")
        conditioned = first_fingerprint(jobs)
    if frozen and conditioned and first_fingerprint(jobs) != conditioned:
        raise ValueError("Retries were conditioned on different first judgments or public feedback")
    functions = bool(jobs and "python_entry" in jobs[0])
    previous = source.get("first_decode")
    if previous and ("task_format" in previous) != functions:
        raise ValueError("The prediction format differs from this task catalog")
    if functions:
        if decoding is not None:
            decoding["task_format"] = function_tasks.FORMAT
        strategy = "none"
        retry = False
    second = decoding if retry else source.get("retry_decode")
    if args.command == "run" and getattr(args, "retry_adapter", None):
        second = dict(second, lora=_adapter(args.retry_adapter))
    return _validate(
        dict(
            first_decode=decoding
            if args.command in ("generate", "run")
            else first.get("first_decode"),
            first_judge=first.get("first_judge") if frozen or args.command == "repair" else judging,
            retry_decode=second,
            retry_judge=judging if strategy != "none" else None,
            strategy=strategy,
            conditioned_on=conditioned,
        )
    )


def separate_retry_adapter(info):
    """Detect a recorded change of LoRA between the two generation stages."""
    first = info.get("first_decode") or {}
    retry = info.get("retry_decode") or {}
    return "lora" in first and "lora" in retry and retry["lora"] != first["lora"]


def check_fixed_adapters(baseline, candidate, fixed):
    """Verify known identities when a label joins two separately recorded stages."""
    for key, expected in (("first_decode", baseline), ("retry_decode", candidate)):
        left = expected.get(key) or {}
        right = fixed.get(key) or {}
        # Old sidecars may omit this field. An explicit null identifies the bare base.
        if "lora" in left and "lora" in right and left["lora"] != right["lora"]:
            stage = "baseline solver" if key == "first_decode" else "candidate repairer"
            raise ValueError(f"Fixed replay uses different LoRA files from the {stage}")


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
        if separate_retry_adapter(info):
            notes.append(f"{label} uses a separate retry adapter. This measures a two-stage policy")
        elif info.get("retry_decode") and (
            ("lora" in (info.get("first_decode") or {})) != ("lora" in info["retry_decode"])
        ):
            notes.append(f"{label} has adapter identity for only one stage")
        n, possible = stats["retries_attempted"], stats["visible_failures"]
        policy = info.get("strategy")
        if not policy:
            missing.append(f"{label} retry policy is missing")
        if n and (policy == "none" or (policy and policy != stats["retry_strategy"])):
            mismatches.append(f"{label} retries disagree with the recorded strategy")
        if n != possible and (n or policy in RETRY_STRATEGIES):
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
    policies = {
        a.get("strategy") or current["retry_strategy"],
        b.get("strategy") or before["retry_strategy"],
    }
    if len(policies) > 1 and policies.issubset(RETRY_STRATEGIES):
        notes.append("Retry strategies differ. This measures a policy change")
    if "mixed" in (current["retry_strategy"], before["retry_strategy"]):
        mismatches.append("Mixed retry strategies within a run")
    phases = ["first"]
    if current["retries_attempted"] or before["retries_attempted"]:
        phases.append("retry")
    for phase in phases:
        for field, name in (("decode", "decoding"), ("judge", "judge")):
            key = phase + "_" + field
            x, y = a.get(key), b.get(key)
            title = f"{phase.title()} {name}"
            if not x or not y:
                missing.append(title + " settings are missing")
            elif x != y:
                # Different adapters are the treatment. Decoding budgets must still match.
                fields = ", ".join(
                    k for k in sorted((set(x) | set(y)) - {"lora"}) if x.get(k) != y.get(k)
                )
                if fields:
                    mismatches.append(f"{title} settings differ ({fields})")
    return {
        "status": "mismatch" if mismatches else ("unverified" if missing else "matched"),
        "warnings": mismatches + missing,
        "notes": notes,
    }
