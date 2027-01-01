"""Single-node inference with one model per process and one writer per batch."""

import multiprocessing
import os
from multiprocessing.connection import wait

from .batch_inference import _base_digest, _generate
from .protocol import _adapter


def check_devices(args):
    if type(args.devices) is not int or args.devices < 1:
        raise ValueError("Set --devices to a positive integer")
    if args.devices == 1:
        return
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise ValueError("Run one CodeForge launcher per node. Do not nest it inside torchrun")
    if args.device == "cpu":
        if args.devices > (os.cpu_count() or 1):
            raise ValueError("Requested more CPU processes than available processors")
        return
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("Install generation dependencies with pip install '.[train]'") from exc
    if args.devices > torch.cuda.device_count():
        raise ValueError("Not enough visible CUDA devices for --devices")
    torch.cuda.set_device(0)


def assign(work, devices, budget):
    """Balance an upper bound on padded tokens. Never split, merge or reseed batches."""
    if devices == 1 or len(work) < 2:
        return [work]
    groups = [[] for _ in range(min(devices, len(work)))]
    loads = [0] * len(groups)

    def cost(item):
        tokens = item[2]
        return len(tokens) * (max(map(len, tokens)) + budget)

    for item in sorted(work, key=cost, reverse=True):
        i = min(range(len(groups)), key=loads.__getitem__)
        groups[i].append(item)
        loads[i] += cost(item)
    return groups


def _replica(rank, args, decode, items):
    import torch

    from .generation import load_generator

    if args.device == "cuda":
        torch.cuda.set_device(rank)
    else:
        torch.set_num_threads(1)
    model = load_generator(args)
    expected = decode["batch"]
    if (
        model.device != expected["device"]
        or model.dtype != expected["dtype"]
        or _base_digest(args) != expected["base_files_sha256"]
        or _adapter(args.adapter) != decode["lora"]
    ):
        raise ValueError("All prediction replicas must use the same weights, device type and dtype")
    for item in items:
        _generate(model, item, args)


def _check(children):
    for child in children:
        if child.exitcode not in (None, 0):
            raise RuntimeError(
                f"Prediction worker {child.name} stopped with exit code {child.exitcode}. "
                "Check the worker error and retry with --resume"
            )


def generate(args, model, decode, work):
    """Use the parent's model for rank zero. The parent alone assembles completed answers."""
    groups = assign(work, args.devices, args.max_new_tokens)
    context = multiprocessing.get_context("spawn")
    children = []
    try:
        for rank, items in enumerate(groups[1:], 1):
            child = context.Process(
                target=_replica,
                args=(rank, args, decode, items),
                name=f"replica-{rank}",
                daemon=True,
            )
            child.start()
            children.append(child)
        for item in groups[0]:
            _check(children)
            _generate(model, item, args)
        pending = {child.sentinel: child for child in children}
        while pending:
            for handle in wait(pending):
                pending.pop(handle).join()
            _check(children)
    finally:
        for child in children:
            if child.is_alive():
                child.terminate()
        for child in children:
            child.join(timeout=5)
            if child.is_alive():
                child.kill()
                child.join()
            child.close()
