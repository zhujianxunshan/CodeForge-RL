"""Verify the archived training code and histories without executing archive contents."""

import argparse
import hashlib
import json
import math
import re
import zipfile
from pathlib import Path

import heldout

ARMS = {
    "p1": ("dpo", "rpo", "simpo"),
    "p2": ("mixed", "public"),
    "p3": ("p3solver", "p3mixed", "p3anchor"),
    "p4": ("p4replay", "p4copy", "p4observed"),
}
SEEDS = (17, 29, 43)


def validate_index(index):
    """The historical SFT parent differs from the shared P3/P4 SFT parent."""
    records = index["runs"]
    names = {a + str(s): p for p, arms in ARMS.items() for a in arms for s in SEEDS}
    names["p3sft17"] = "p3"
    if index["version"] != 1 or set(names) != set(records):
        raise ValueError("Expected all 33 preference fits and the shared SFT fit")
    earlier = records["dpo17"]["parent"]
    clean = records["p3sft17"]["weights"]
    if not isinstance(earlier, str) or not re.fullmatch(r"[a-f0-9]{64}", earlier):
        raise ValueError("Expected the historical SFT digest")
    children = {r["weights"] for r in records.values()}
    if earlier in children or len(children) != len(records):
        raise ValueError("Missing independent fits or distinct parent checkpoints")
    total = 0
    for name, group in names.items():
        meta = records[name]
        sft = name == "p3sft17"
        expected_parent = clean if group in ("p3", "p4") else earlier
        if sft:
            expected_parent = None
        rows = 1824 if sft else {"p1": 2048, "p2": 2048, "p3": 1840, "p4": 2144}[group]
        if (
            meta["study"] != group
            or meta["snapshot"] != ("p3" if group == "p4" else group)
            or meta["parent"] != expected_parent
            or any(
                not re.fullmatch(r"[0-9a-f]{64}", h)
                for h in (meta["weights"], meta["input_sha256"])
            )
            or type(meta["rows"]) is not int
            or type(meta["steps"]) is not int
            or meta["rows"] != rows
            or meta["steps"] != rows // (32 if sft else 16)
            or type(meta["seconds"]) is not int
            or meta["seconds"] <= 0
        ):
            raise ValueError(f"Inconsistent training record for {name}")
        if not sft:
            reference = records[name[:-2] + "17"]
            if meta["input_sha256"] != reference["input_sha256"]:
                raise ValueError(f"Different training data across seeds for {name}")
        total += meta["steps"]
    return {
        "fits": len(names),
        "updates": total,
        "successful_seconds": sum(v["seconds"] for v in records.values()),
    }


def check_record(name, meta, config, log):
    (stage,) = config["stages"]
    options = log["options"]
    if (
        config["output"] != "results/" + name + "-train"
        or config["profile"] != options["profile"]
        or options["profile"] != "coder-3b"
        or stage["method"] != log["method"]
        or stage["seed"] != int(name[-2:])
        or any(options.get(k) != v for k, v in stage.items() if k not in ("method", "data"))
        or meta["weights"] != log["adapter_sha256"]
        or meta["parent"] != log["parent_adapter_sha256"]
        or meta["rows"] != log["rows"]
        or sum(log["kinds"].values()) != log["rows"]
        or meta["steps"] != log["steps"]
        or len(log["history"]) != log["steps"]
        or stage["batch"] * log["steps"] != log["rows"]
    ):
        raise ValueError(f"Configuration or checkpoint mismatch for {name}")
    for i, event in enumerate(log["history"], 1):
        if (
            event["batch"] != i
            or event["steps"] != i
            or event["epoch"] != 1
            or not math.isfinite(event["loss"])
            or not 0 < event["lr"] <= stage["lr"]
        ):
            raise ValueError(f"Invalid history for {name} at step {i}")


def verify_archive(index, path):
    # Identify the exact, bounded asset before opening its ZIP directory.
    if (
        path.stat().st_size > 2**22
        or hashlib.sha256(path.read_bytes()).hexdigest() != index["sha256"]
    ):
        raise ValueError("Study archive SHA-256 differs from the published index")
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        if len(names) != len(set(names)) or len(names) != index["members"]:
            raise ValueError("Unexpected archive membership")
        want = "".join(
            hashlib.sha256(archive.read(n)).hexdigest() + "  " + n + "\n"
            for n in sorted(names)
            if n != "SHA256SUMS"
        )
        if want.encode() != archive.read("SHA256SUMS"):
            raise ValueError("Member checksum mismatch")
        for name, meta in index["runs"].items():
            archive.getinfo(meta["snapshot"] + "/codeforge/training/engine.py")
            config = json.loads(archive.read("configs/" + name + "-train.json"))
            log = json.loads(archive.read("records/" + name + ".json"))
            check_record(name, meta, config, log)
    return len(names)


def verify_selection(records, selection):
    heldout._groups(selection)
    compared = [name for members in selection["families"].values() for name in members]
    if (
        len(set(compared)) != 12
        or len(compared) != 12
        or any(
            name not in records
            or not isinstance(selection.get("models", {}).get(name), dict)
            or records[name]["weights"] != selection["models"][name].get("weights")
            for name in compared
        )
    ):
        raise ValueError("The selected weights differ from the training archive index")
    return len(compared)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="Study ZIP from the 0.3.0 release")
    parser.add_argument("--selection", type=Path, help="Frozen results/external/checkpoints.json")
    opt = parser.parse_args()
    index = json.loads(
        (Path(__file__).resolve().parent / "protocols/study-snapshots.json").read_text(
            encoding="utf-8"
        )
    )
    result = validate_index(index)
    if opt.archive:
        result["verified_archive_files"] = verify_archive(index, opt.archive)
    if opt.selection:
        selection = json.loads(opt.selection.read_text(encoding="utf-8"))
        result["matched_weight_digests"] = verify_selection(index["runs"], selection)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
