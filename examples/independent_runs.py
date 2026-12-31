"""Validate a matched group of experiment configs, then train independent adapters."""

import json
import tempfile
from pathlib import Path

from codeforge.experiment import experiment
from codeforge.io import dump


def train_many(args, configs, check_training):
    if not configs:
        raise ValueError("No training configurations")
    # Reject malformed input before training the first arm. Dry runs leave no files.
    with tempfile.TemporaryDirectory() as tmp:
        fingerprints = {}
        for name, config in configs.items():
            path = Path(tmp) / (name + ".json")
            dump(path, config)
            plan = experiment(path, dry_run=True, until="train")
            fingerprints[name] = plan["fingerprint"]
    if args.dry_run:
        return {"training_runs": list(configs), "training_tasks": plan["tasks"]["train"]}
    root = args.out
    if args.resume:
        prior = json.loads((root / "plan.json").read_text(encoding="utf-8"))
        if prior != fingerprints:
            raise ValueError("Cannot resume after changing the inputs, seeds or settings")
    else:
        root.mkdir(mode=0o700, parents=True, exist_ok=False)
        dump(root / "plan.json", fingerprints)
    for name, config in configs.items():
        path = root / (name + ".json")
        if path.exists():
            if json.loads(path.read_text(encoding="utf-8")) != config:
                raise ValueError(f"Unexpected change to {path}")
        else:
            dump(path, config)
        resume = args.resume and (root / name / "run.json").is_file()
        experiment(path, resume=resume, until="train")
        recorded = json.loads((root / name / "run.json").read_text(encoding="utf-8"))
        if recorded["fingerprint"] != fingerprints[name]:
            raise ValueError(f"Training inputs changed during {name}")
    return check_training(root, configs)
