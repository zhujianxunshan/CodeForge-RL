"""Single-node data parallelism for LoRA. Sum already normalized gradients before clipping."""

import json
import os
import tempfile
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from codeforge.io import digest, dump


def _worker(rank, args, directory, expected):
    from . import _read_training, engine

    backend = "gloo" if args.device == "cpu" else "nccl"
    if backend == "nccl":
        torch.cuda.set_device(rank)
        # Separate worker processes on the same node. No discovery of external peers.
        os.environ["NCCL_SOCKET_IFNAME"] = "=lo"
    else:
        torch.set_num_threads(1)
        os.environ["GLOO_SOCKET_IFNAME"] = "lo0" if os.uname().sysname == "Darwin" else "lo"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    rendezvous = dist.FileStore(str(directory / "peers"), args.devices)
    dist.init_process_group(
        backend=backend,
        store=rendezvous,
        rank=rank,
        world_size=args.devices,
        timeout=timedelta(minutes=10),
    )
    try:
        rows, tasks = _read_training(args)
        if digest([rows, tasks]) != expected:
            raise ValueError("Training inputs changed between validation and worker startup")
        args.out = directory / "adapter"
        result = engine.run(args, rows, tasks, group=Replicas(rank, args.devices))
        if rank == 0:
            dump(directory / "result.json", result)
        dist.barrier()
    finally:
        dist.destroy_process_group()


def launch(args, rows, tasks):
    """Launch one worker per visible device. Only rank zero exports an adapter."""
    cuda = args.device != "cpu"
    if cuda and (not torch.cuda.is_available() or torch.cuda.device_count() < args.devices):
        raise ValueError("Not enough visible CUDA devices. Use --device cpu for a CPU check")
    if not dist.is_available() or not (
        dist.is_nccl_available() if cuda else dist.is_gloo_available()
    ):
        raise RuntimeError("The PyTorch build needs NCCL for GPU or Gloo for CPU data parallelism")
    if not cuda and args.devices > (os.cpu_count() or 1):
        raise ValueError("Requested more CPU processes than available processors")
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise ValueError("Run one CodeForge launcher per node. Do not nest it inside torchrun")
    args.out.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out.parent, prefix=".cf-workers-") as tmp:
        directory = Path(tmp).resolve()
        mp.spawn(
            _worker,
            args=(args, directory, digest([rows, tasks])),
            nprocs=args.devices,
            join=True,
        )
        result = json.loads((directory / "result.json").read_text(encoding="utf-8"))
        if args.out.exists():
            raise FileExistsError(f"Refusing to overwrite {args.out}")
        (directory / "adapter").rename(args.out)
        return dict(result, out=str(args.out))


class Replicas:
    def __init__(self, rank, size):
        self.rank = rank
        self.size = size

    def local(self, rows):
        """Give long and short examples to each worker without duplicating the tail."""
        ordered = sorted(
            rows,
            key=lambda r: len(r["prefix"]) + max(len(r["target"]), len(r.get("rejected", ()))),
        )
        return ordered[self.rank :: self.size]

    @torch.no_grad()
    def initialize(self, params):
        # Synchronize the LoRA only. The frozen base is read from identical local files.
        for param in params:
            dist.broadcast(param, src=0)

    @torch.no_grad()
    def references(self, model, rows, budget, score):
        """Compute each frozen preference margin once, before shuffling for training."""
        score(model, rows[self.rank :: self.size], budget)
        values = torch.tensor(
            [[r.get("reference", 0.0), r.get("reference_chosen", 0.0)] for r in rows],
            device=model.device,
            dtype=torch.float32,
        )
        dist.all_reduce(values, op=dist.ReduceOp.SUM)
        for row, (margin, chosen) in zip(rows, values.tolist()):
            row["reference"] = margin
            row["reference_chosen"] = chosen
        if rows and "guard_positions" in rows[0]:
            # One rank scored each row. Flatten the ragged arrays in original file order.
            sizes = [len(r["guard_positions"]) for r in rows]
            selected = torch.tensor(
                [v for r, size in zip(rows, sizes) for v in r.get("guard_reference", [0.0] * size)],
                device=model.device,
                dtype=torch.float32,
            )
            dist.all_reduce(selected, op=dist.ReduceOp.SUM)
            for row, scores in zip(rows, selected.cpu().split(sizes)):
                row["guard_reference"] = scores.tolist()

    @torch.no_grad()
    def gradients(self, params, total, forwards, extra):
        """An idle rank in a short tail contributes zero, even with weight decay."""
        device = params[0].device
        # Only sum the gradient of a parameter if some worker actually exercised it.
        counts = torch.tensor(
            [total, forwards, extra, *(int(p.grad is not None) for p in params)],
            device=device,
            dtype=torch.float64,
        )
        dist.all_reduce(counts, op=dist.ReduceOp.SUM)
        loss, n, additional, *used = counts.tolist()
        active = [p for p, seen in zip(params, used) if seen]
        if not active:
            raise RuntimeError("No trainable gradients for this batch")
        parts = [p.grad if p.grad is not None else torch.zeros_like(p) for p in active]
        flat = torch.cat([part.reshape(-1) for part in parts])
        dist.all_reduce(flat, op=dist.ReduceOp.SUM)
        for param, reduced in zip(active, flat.split([p.numel() for p in active])):
            param.grad = reduced.view_as(param).to(dtype=param.dtype)
        return loss, int(n), int(additional)
