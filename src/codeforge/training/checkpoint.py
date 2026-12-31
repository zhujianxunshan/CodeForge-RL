"""One replaceable, tensor-only snapshot at a completed SFT/preference update."""

import hashlib
import json
import math
import os
import tempfile
from pathlib import Path

import torch
from safetensors import SafetensorError, safe_open
from safetensors.torch import save_file

from codeforge.io import digest


def _checksum(tensors, record):
    checksum = hashlib.sha256(record.encode("utf-8"))
    for name, tensor in sorted(tensors.items()):
        checksum.update(digest([name, str(tensor.dtype), list(tensor.shape)]).encode())
        checksum.update(tensor.reshape(-1).view(torch.uint8).numpy())
    return checksum.hexdigest()


def _read(path):
    try:
        with safe_open(str(path), framework="pt", device="cpu") as snapshot:
            metadata = snapshot.metadata()
            record = metadata["record"]
            keys = snapshot.keys()
            tensors = {key: snapshot.get_tensor(key) for key in keys}
            if metadata["sha256"] != _checksum(tensors, record):
                raise ValueError("Damaged optimizer checkpoint")
            return json.loads(record), tensors
    except (SafetensorError, TypeError, KeyError, json.JSONDecodeError) as error:
        raise ValueError("Invalid optimizer checkpoint") from error


def _rng_states(device, replicas):
    """Keep independent random streams even if workers saw different microbatches."""
    streams = {"cpu": torch.get_rng_state()}
    if device.type == "cuda":
        streams["cuda"] = torch.cuda.get_rng_state(device)
    tensors = {}
    for name, stream in streams.items():
        if replicas:
            group = [torch.empty_like(stream, device=device) for _ in range(replicas.size)]
            torch.distributed.all_gather(group, stream.to(device))
        else:
            group = [stream]
        for rank, state in enumerate(group):
            tensors[f"rng.{rank}.{name}"] = state.cpu()
    return tensors


def _parameter_state(tensors, name, param, key):
    value = tensors[f"{name}.{key}"]
    if value.dtype != param.dtype or value.shape != param.shape:
        raise ValueError("Optimizer checkpoint shape or type mismatch")
    return value.to(param.device)


class Checkpoint:
    """Resume from the last committed step, after computing frozen references."""

    def __init__(self, args, model, optimizer, manifest, replicas, batches):
        self.path = args.checkpoint_path
        self.every = args.checkpoint_every
        self.optimizer = optimizer
        self.replicas = replicas
        self.rank = replicas.rank if replicas else 0
        self.batches = batches
        self.limit = batches * args.epochs
        self.device = model.device
        self.parameters = {k: p for k, p in model.named_parameters() if p.requires_grad}
        self.identity = digest(
            [1, args.checkpoint_id, dict(manifest, device=self.device.type), list(self.parameters)]
        )

    @torch.no_grad()
    def restore(self):
        if self.path.is_symlink():
            raise ValueError("Unexpected symbolic link in optimizer checkpoint")
        if not self.path.exists():
            return []
        if not self.path.is_file():
            raise ValueError("Expected a regular optimizer checkpoint")
        record, tensors = _read(self.path)
        if record.get("identity") != self.identity:
            raise ValueError("Optimizer checkpoint does not match this training stage")
        history = record["history"]
        if not 1 <= len(history) <= self.limit or any(
            h["steps"] != i + 1
            or h["batch"] != i + 1
            or h["epoch"] != 1 + i // self.batches
            or not math.isfinite(h["loss"])
            for i, h in enumerate(history)
        ):
            raise ValueError("Inconsistent optimizer checkpoint history")
        for name, param in self.parameters.items():
            param.copy_(_parameter_state(tensors, name, param, "value"))
            if name + ".step" in tensors:
                self.optimizer.state[param] = {
                    "step": tensors[name + ".step"].clone(),
                    "exp_avg": _parameter_state(tensors, name, param, "exp_avg"),
                    "exp_avg_sq": _parameter_state(tensors, name, param, "exp_avg_sq"),
                }
        for group in self.optimizer.param_groups:
            group["lr"] = history[-1]["lr"]
        torch.set_rng_state(tensors[f"rng.{self.rank}.cpu"])
        if self.device.type == "cuda":
            torch.cuda.set_rng_state(tensors[f"rng.{self.rank}.cuda"], self.device)
        return history

    def save(self, history):
        if len(history) % self.every and len(history) != self.limit:
            return
        tensors = _rng_states(self.device, self.replicas)
        if self.rank:
            return
        for name, param in self.parameters.items():
            tensors[name + ".value"] = param.detach().contiguous().cpu()
            state = self.optimizer.state.get(param)
            if state:
                for key in ("step", "exp_avg", "exp_avg_sq"):
                    tensors[f"{name}.{key}"] = state[key].detach().contiguous().cpu()
        record = json.dumps(
            {"identity": self.identity, "history": history},
            allow_nan=False,
            separators=(",", ":"),
        )
        metadata = {"record": record, "sha256": _checksum(tensors, record)}
        with tempfile.TemporaryDirectory(dir=self.path.parent) as folder:
            tmp = Path(folder) / "state.safetensors"
            save_file(tensors, str(tmp), metadata=metadata)
            with tmp.open("rb") as stream:
                os.fsync(stream.fileno())
            tmp.replace(self.path)
