"""Small, versioned experiment files. All paths are relative to the file."""

import json
import math
import re
from pathlib import Path

from . import coder
from .build import SFT_SOURCES
from .io import RETRY_STRATEGIES, dump
from .pairs import DPO_CONTEXTS
from .training import SFT_CONTEXTS, preference_settings, retention

_SCHEMA = 1
_MAX_BYTES = 256 * 1024
_DECODING = {"samples", "temperature", "max_new_tokens", "seed"}
_METHOD_FIELDS = {
    "sft": {
        "checkpoint_every",
        "devices",
        "micro_batch_tokens",
        "edit_weight",
        "copy_penalty",
        "sft_context",
        "sft_loss",
        "first_kl",
        "first_kl_mode",
        "first_kl_tokens",
    },
    "dpo": {
        "devices",
        "checkpoint_every",
        "micro_batch_tokens",
        "beta",
        "preference_loss",
        "rpo_alpha",
        "simpo_gamma",
        "dpop_lambda",
        "rpo_anchor",
        "rpo_replay",
        "rpo_token_guard",
        "reference_batching",
        "paired_negatives",
    },
    "grpo": {"samples", "max_new_tokens", "temperature"},
}
_METRICS = ("first_rate", "final_rate", "coverage", "final_coverage")
_DEFAULT_LIMITS = ("max_first_drop_pp", "max_timeout_increase_pp", "min_gain_pp")
_LIMITS = (*_DEFAULT_LIMITS, "max_fixed_repair_drop_pp")


def _unique(items):
    result = {}
    for key, value in items:
        if not isinstance(key, str) or key in result:
            raise ValueError("Expected unique string keys in configuration")
        result[key] = value
    return result


def _yaml():
    try:
        import yaml
    except ImportError as exc:
        raise ValueError("Install codeforge-rl[config] for YAML or use a JSON config") from exc
    return yaml


def _load_yaml(text):
    yaml = _yaml()

    class SafeConfig(yaml.SafeLoader):
        def compose_node(self, parent, index):
            event = self.peek_event()
            if isinstance(event, yaml.AliasEvent) or getattr(event, "anchor", None):
                raise ValueError("YAML anchors and aliases are not supported")
            return super().compose_node(parent, index)

        def construct_mapping(self, node, deep=False):
            return _unique(self.construct_pairs(node, deep=deep))

    try:
        return yaml.load(text, Loader=SafeConfig)
    except yaml.YAMLError as exc:
        raise ValueError("Invalid YAML configuration") from exc


def _mapping(value, allowed, name):
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be a mapping")
    unknown = sorted(set(value) - set(allowed))
    if unknown:
        raise ValueError(f"Unknown {name} option {unknown[0]}")
    return value


def _choice(value, choices, name):
    if value not in choices:
        raise ValueError(f"Invalid {name}. Choose from {', '.join(choices)}")
    return value


def _name(value):
    if (
        not isinstance(value, str)
        or not re.fullmatch("[a-z][a-z0-9_-]{0,47}", value)
        or value in ("base", "baseline", "current")
    ):
        raise ValueError(
            "Use a lowercase checkpoint name starting with a letter, distinct from base, baseline and current"
        )
    return value


def _numbers(values):
    for key, value in values.items():
        if key in {
            "samples",
            "max_new_tokens",
            "seed",
            "epochs",
            "batch",
            "max_length",
            "micro_batch_tokens",
            "first_kl_tokens",
            "checkpoint_every",
            "devices",
            "rank",
            "per_task",
            "bootstrap",
        }:
            if type(value) is not int or value < (0 if key in ("bootstrap", "seed") else 1):
                raise ValueError(f"Invalid integer for {key}")
            if key == "bootstrap" and value and not 100 <= value <= 10000:
                raise ValueError("bootstrap must be 0 or between 100 and 10000")
            if key == "seed" and value > 2**63 - 1:
                raise ValueError("Use a 63-bit seed")
        if key in (
            "lr",
            "first_kl",
            "temperature",
            "timeout",
            "copy_penalty",
            "edit_weight",
            "beta",
            "rpo_alpha",
            "simpo_gamma",
            "dpop_lambda",
            "max_ratio",
            *_LIMITS,
        ):
            if (
                type(value) not in (float, int)
                or abs(value) > 1e100
                or not math.isfinite(value)
                or value < 0
                or (
                    not value
                    and key
                    not in (
                        "temperature",
                        "copy_penalty",
                        "rpo_alpha",
                        "simpo_gamma",
                        "dpop_lambda",
                        *_LIMITS,
                    )
                )
            ):
                raise ValueError(f"Invalid number for {key}")
            if key in _LIMITS and value > 100:
                raise ValueError(f"{key} cannot exceed 100 percentage points")
            if key == "max_ratio" and value < 1:
                raise ValueError("max_ratio must be at least 1")
        if (
            key in ("strict", "fixed_repairs", "include_code", "deterministic")
            and type(value) is not bool
        ):
            raise ValueError(f"Expected a boolean for {key}")


def _path(base, value, name):
    if not isinstance(value, str) or not value.strip() or "\0" in value:
        raise ValueError(f"Provide a path for {name}")
    return (base / value).resolve()


def _stages(config, root):
    stages = config.get("stages", [])
    if not isinstance(stages, list):
        raise ValueError("stages must be a list")
    common = {
        "method",
        "name",
        "data",
        "epochs",
        "lr",
        "max_length",
        "batch",
        "seed",
        "deterministic",
    }
    seen = set(config["checkpoints"])
    for i, stage in enumerate(stages):
        if not isinstance(stage, dict):
            raise ValueError("Each stage needs a method")
        key = _choice(stage.get("method"), tuple(_METHOD_FIELDS), "training method")
        allowed = common | _METHOD_FIELDS[key] | ({"rank"} if i == 0 else set())
        _mapping(stage, allowed, key)
        _numbers(stage)
        default_batch = (
            {"sft": 32, "dpo": 16, "grpo": 6}[key] if config["profile"] == "coder-3b" else 1
        )
        if stage.get("devices", 1) > 1 and stage["devices"] > stage.get("batch", default_batch):
            raise ValueError("devices cannot exceed the global batch size")
        if key == "dpo":
            preference_settings(
                stage.get("preference_loss", "dpo"),
                stage.get("rpo_alpha"),
                stage.get("simpo_gamma"),
                stage.get("rpo_anchor"),
                stage.get("dpop_lambda"),
                stage.get("rpo_token_guard"),
                stage.get("reference_batching"),
                stage.get("epochs", 1),
                stage.get("paired_negatives"),
                stage.get("rpo_replay"),
            )
            if "rpo_replay" in stage:
                if "data" not in stage:
                    raise ValueError("rpo_replay requires prepared preference data")
                stage["rpo_replay"] = _path(root, stage["rpo_replay"], "RPO replay")
        if key == "sft":
            if "sft_loss" in stage:
                _choice(stage["sft_loss"], retention.LOSSES, "sft_loss")
            if "first_kl_mode" in stage:
                _choice(stage["first_kl_mode"], retention.POSITIONS, "first_kl_mode")
            retention.settings(
                key,
                stage.get("sft_loss"),
                stage.get("first_kl"),
                stage.get("first_kl_tokens"),
                stage.get("first_kl_mode"),
                adapter=i > 0 or "starting_adapter" in config,
                context=stage.get("sft_context"),
            )
        if "sft_context" in stage:
            _choice(stage["sft_context"], SFT_CONTEXTS, "sft_context")
            if stage.get("edit_weight", 1) != 1 or stage.get("copy_penalty", 0) != 0:
                raise ValueError("Matched SFT contexts need edit_weight 1 and copy_penalty 0")
        if key == "grpo" and (stage.get("samples", 6) < 2 or stage.get("temperature", 0.8) <= 0):
            raise ValueError("GRPO requires at least two samples and positive temperature")
        name = _name(stage.setdefault("name", key))
        if name in seen:
            raise ValueError(f"Duplicate checkpoint {name}")
        seen.add(name)
        if "data" in stage:
            stage["data"] = _path(root, stage["data"], "stage data")
        if config["profile"] == "coder-3b" and (
            stage.get("rank", 16) != 16 or stage.get("epochs", 1) != 1
        ):
            raise ValueError("coder-3b requires rank 16 and one epoch")
    prepared = sum("data" in stage for stage in stages)
    if prepared and (prepared != len(stages) or "collect" in config):
        raise ValueError("Provide data for every stage or use collection, never both")
    if stages and not prepared and config["profile"] == "coder-3b":
        raise ValueError("Use prepared stage data with coder-3b. See the 3B recipe")
    if stages and not prepared:
        config.setdefault("collect", {})
        if any("sft_context" in stage for stage in stages) and (
            not isinstance(config["collect"], dict)
            or config["collect"].get("sft_source") != "repair"
        ):
            raise ValueError("Matched SFT contexts require collect.sft_source set to repair")
    if not stages and not config["checkpoints"] and "collect" not in config:
        raise ValueError("A live run needs stages, checkpoints or collection")
    return stages


def load_config(path):
    path = Path(path).resolve()
    if path.stat().st_size > _MAX_BYTES:
        raise ValueError("Configuration exceeds 256 KiB")
    text = path.read_text(encoding="utf-8")
    try:
        if path.suffix.lower() == ".json":
            config = json.loads(text, object_pairs_hook=_unique)
        elif path.suffix.lower() in (".yml", ".yaml"):
            config = _load_yaml(text)
        else:
            raise ValueError("Use a .json, .yaml or .yml configuration file")
    except RecursionError as exc:
        raise ValueError("Configuration is nested too deeply") from exc
    if (
        not isinstance(config, dict)
        or type(config.get("version")) is not int
        or config["version"] != _SCHEMA
    ):
        raise ValueError("Expected experiment version 1")
    mode = _choice(config.get("mode"), ("demo", "live", "replay"), "mode")
    allowed = {"version", "mode", "output", "evaluation"}
    if mode != "demo":
        allowed.update(("checkpoints", "select"))
    if mode == "live":
        allowed.update(
            (
                "model",
                "device",
                "profile",
                "tasks",
                "judge",
                "stages",
                "collect",
                "baseline_adapter",
                "starting_adapter",
            )
        )
    if mode == "replay":
        allowed.update(("baseline", "records", "fixed", "training"))
    _mapping(config, allowed, "experiment")
    root = path.parent
    config["output"] = _path(root, config.get("output"), "output")
    fields = {"bootstrap", "seed", "include_code"}
    if mode != "demo":
        fields.update(("split", "strict", "pass_at"))
    if mode == "live":
        fields.update(_DECODING | {"strategy", "fixed_repairs"})
    ev = _mapping(config.setdefault("evaluation", {}), fields, "evaluation")
    _numbers(ev)
    if "pass_at" in ev:
        ks = ev["pass_at"]
        if (
            not isinstance(ks, list)
            or not ks
            or any(type(k) is not int or k < 1 for k in ks)
            or len(ks) != len(set(ks))
        ):
            raise ValueError("pass_at requires a list of distinct positive integers")
        if mode == "live" and (ev.get("temperature", 0.75) <= 0 or max(ks) > ev.get("samples", 1)):
            raise ValueError(
                "pass_at requires positive temperature and at least k samples per task"
            )
    _choice(ev.setdefault("split", "dev"), ("dev", "test"), "evaluation split")
    ev.setdefault("strict", mode == "live")
    ev.setdefault("bootstrap", 0)
    ev.setdefault("seed", 17)
    ev.setdefault("include_code", False)
    if "select" in config:
        if ev["split"] != "dev" or not ev["strict"]:
            raise ValueError("Checkpoint selection requires strict dev evaluation")
        select = _mapping(config["select"], {"metric", *_LIMITS}, "select")
        _numbers(select)
        _choice(select.setdefault("metric", "final_rate"), _METRICS, "selection metric")
        for key in _DEFAULT_LIMITS:
            select.setdefault(key, 0)
    protect_repairs = "max_fixed_repair_drop_pp" in config.get("select", {})
    if mode == "demo":
        return config
    checkpoints = config.setdefault("checkpoints", {})
    if not isinstance(checkpoints, dict):
        raise ValueError("checkpoints must map names to paths")
    config["checkpoints"] = {_name(k): _path(root, v, k) for k, v in checkpoints.items()}
    if mode == "replay":
        if not checkpoints:
            raise ValueError("Replay needs at least one checkpoint")
        config["baseline"] = _path(root, config.get("baseline"), "baseline")
        if "fixed" in config:
            fixed = _mapping(config["fixed"], checkpoints, "fixed checkpoint")
            config["fixed"] = {k: _path(root, v, k) for k, v in fixed.items()}
        if protect_repairs and set(config.get("fixed", {})) != set(checkpoints):
            raise ValueError(
                "max_fixed_repair_drop_pp requires a fixed replay for every checkpoint"
            )
        if "records" in config:
            config["records"] = _path(root, config["records"], "records")
        logs = config.setdefault("training", {})
        if not isinstance(logs, dict):
            raise ValueError("training must map stage names to training.json files")
        config["training"] = {_name(k): _path(root, v, k) for k, v in logs.items()}
        return config
    config["model"] = _path(root, config.get("model"), "model")
    if "baseline_adapter" in config:
        config["baseline_adapter"] = _path(root, config["baseline_adapter"], "baseline_adapter")
    if "starting_adapter" in config:
        config["starting_adapter"] = _path(root, config["starting_adapter"], "starting_adapter")
        if not config.get("stages"):
            raise ValueError("starting_adapter requires a training stage")
    if "tasks" in config:
        config["tasks"] = _path(root, config["tasks"], "tasks")
    _choice(config.setdefault("device", "auto"), ("auto", "cpu", "cuda"), "device")
    _choice(
        config.setdefault("profile", "default"),
        coder.PROFILES,
        "profile",
    )
    _choice(ev.setdefault("strategy", "repair"), RETRY_STRATEGIES, "retry strategy")
    if ev.setdefault("fixed_repairs", False) and ev["strategy"] != "repair":
        raise ValueError("fixed_repairs requires the repair strategy")
    if protect_repairs and not ev["fixed_repairs"]:
        raise ValueError("max_fixed_repair_drop_pp requires evaluation.fixed_repairs")
    if not ev["strict"]:
        raise ValueError("Live experiments use strict comparisons")
    judge = _mapping(config.setdefault("judge", {}), {"image", "timeout"}, "judge")
    _numbers(judge)
    image = judge.setdefault("image", "python:3.12-alpine")
    if (
        not isinstance(image, str)
        or not image
        or image.startswith("-")
        or any(ch.isspace() for ch in image)
    ):
        raise ValueError("Invalid Docker image")
    judge.setdefault("timeout", 3.0)
    config["stages"] = _stages(config, root)
    if "starting_adapter" in config and "rank" in config["stages"][0]:
        raise ValueError("The starting_adapter determines LoRA rank")
    if "baseline_adapter" in config and not (config["stages"] or checkpoints):
        raise ValueError("baseline_adapter is an evaluation control and requires a candidate")
    if "collect" in config:
        collection = _mapping(
            config["collect"],
            _DECODING | {"per_task", "max_ratio", "sft_source", "dpo_context"},
            "collect",
        )
        _numbers(collection)
        _choice(collection.get("sft_source", "mixed"), SFT_SOURCES, "sft_source")
        _choice(collection.get("dpo_context", "first"), DPO_CONTEXTS, "dpo_context")
        if collection.get("dpo_context", "first") == "first" and any(
            s.get("rpo_anchor") == "problem" for s in config["stages"]
        ):
            raise ValueError(
                "Use mixed or public, copy or observed dpo_context for problem-only RPO supervision"
            )
        collection.setdefault("samples", 4)
    if (config["stages"] or "collect" in config) and ev["split"] == "test":
        raise ValueError(
            "Use dev during training. Evaluate a frozen adapter on test in a separate run"
        )
    return config


def initialize(folder, live=False, fmt="json", *, prepared=False):
    """Write a new example without copying user inputs or loading any model."""
    if live and prepared:
        raise ValueError("Choose either a task catalog or prepared training rows")
    if fmt not in ("json", "yaml"):
        raise ValueError("Expected a JSON or YAML configuration")
    cfg = {
        "version": _SCHEMA,
        "mode": "live" if live or prepared else "demo",
        "output": "runs/first",
    }
    if prepared:
        cfg.update(
            model="models/base",
            device="cuda",
            profile="default",
            output="runs/fit",
            stages=[
                dict(
                    method="sft",
                    data="private/sft.jsonl",
                    batch=8,
                    lr=1e-4,
                    micro_batch_tokens=1536,
                    rank=16,
                    seed=17,
                ),
                dict(
                    method="dpo",
                    data="private/dpo.jsonl",
                    batch=8,
                    lr=4e-5,
                    micro_batch_tokens=1536,
                    seed=43,
                ),
            ],
        )
    elif live:
        cfg.update(
            model="models/base",
            tasks="tasks.jsonl",
            device="auto",
            collect={"samples": 4, "temperature": 0.75, "max_new_tokens": 768},
            stages=[{"method": "sft", "rank": 16, "epochs": 1}],
            evaluation={"split": "dev", "samples": 2, "bootstrap": 1000, "fixed_repairs": True},
            select={"metric": "final_rate", "max_first_drop_pp": 0, "max_timeout_increase_pp": 0},
        )
    else:
        cfg["evaluation"] = {"include_code": True}
    yaml = _yaml() if fmt == "yaml" else None
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False, mode=0o700)
    file = folder / ("experiment." + fmt)
    if yaml:
        file.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    else:
        dump(file, cfg)
    (folder / ".gitignore").write_text(
        "runs/\nmodels/\n*.jsonl\n*.jsonl.meta.json\nprivate/\n", encoding="utf-8"
    )
    result = {"config": str(file), "mode": cfg["mode"]}
    if prepared:
        for name in ("private", "models"):
            (folder / name).mkdir(mode=0o700)
        mapping = folder / "training-map.json"
        dump(mapping, {"problem": "question", "target": "chosen"})
        result["mapping"] = str(mapping)
    return result
