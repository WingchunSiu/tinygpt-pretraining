"""Unprofiled timing or separate CUDA/NCCL timeline capture, one configuration."""
import argparse
import json
import os
import time
from contextlib import ExitStack, contextmanager, nullcontext
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler

from data.dataset import TokenDataset
from experiments.common import autocast, model_for, sync, write_json


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--batch", type=int, required=True)
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--warmup", type=int, default=100)
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--profile", choices=["none", "nsys", "torch"], default="none")
    p.add_argument("--cpu-test", action="store_true")
    args = p.parse_args()
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if not args.cpu_test:
        assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        torch.cuda.set_device(local_rank)
    device = torch.device("cpu" if args.cpu_test else f"cuda:{local_rank}")
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = True
    if world > 1:
        dist.init_process_group("gloo" if args.cpu_test else "nccl")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    root = Path(args.data)
    meta = json.loads((root/"meta.json").read_text())
    model, init_hash = model_for("tiny" if args.cpu_test else "124m", meta, args.seed, device)
    optimizer = model.configure_optimizers(0.1, 1e-4, (0.9, 0.95), device.type)
    if world > 1:
        model = DDP(model, device_ids=None if args.cpu_test else [local_rank])
    dataset = TokenDataset(root, "train", meta["block_size"])
    sampler = DistributedSampler(dataset, num_replicas=world, rank=rank, seed=7331, drop_last=True) if world > 1 else None
    batches = DataLoader(dataset, batch_size=args.batch, sampler=sampler,
        shuffle=sampler is None, drop_last=True, num_workers=0 if args.cpu_test else 2,
        persistent_workers=not args.cpu_test, pin_memory=not args.cpu_test,
        generator=torch.Generator().manual_seed(7331))
    if len(batches) == 0:
        raise ValueError("Dataset too small")
    iterator = iter(batches)
    epoch = 0
    @contextmanager
    def region(name):
        if args.profile == "none":
            yield
            return
        with torch.profiler.record_function(name):
            if device.type == "cuda":
                torch.cuda.nvtx.range_push(name)
            try:
                yield
            finally:
                if device.type == "cuda":
                    torch.cuda.nvtx.range_pop()
    def update():
        nonlocal iterator, epoch
        with region("data_loading"):
            try:
                x, y = next(iterator)
            except StopIteration:
                epoch += 1
                if sampler:
                    sampler.set_epoch(epoch)
                iterator = iter(batches)
                x, y = next(iterator)
        with region("host_to_device"):
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with region("forward"), autocast(device):
            _, loss = model(x, y)
        with region("backward_including_ddp_sync"):
            loss.backward()
        with region("gradient_clip_and_optimizer"):
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        return loss
    for _ in range(args.warmup):
        update()
    if world > 1:
        dist.barrier()
    sync(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    profiler = None
    if args.profile == "torch":
        activities = [torch.profiler.ProfilerActivity.CPU]
        if device.type == "cuda":
            activities.append(torch.profiler.ProfilerActivity.CUDA)
        profiler = torch.profiler.profile(activities=activities, record_shapes=True,
                                          profile_memory=True, with_stack=False)
    if args.profile == "nsys":
        torch.cuda.cudart().cudaProfilerStart()
    with profiler if profiler is not None else nullcontext():
        started_ns = time.time_ns()
        started = time.perf_counter()
        for _ in range(args.steps):
            with region("training_step"):
                loss = update()
            if profiler:
                profiler.step()
        sync(device)
        elapsed = time.perf_counter() - started
        ended_ns = time.time_ns()
    max_elapsed = torch.tensor(elapsed, device=device, dtype=torch.float64)
    if world > 1:
        dist.all_reduce(max_elapsed, op=dist.ReduceOp.MAX)
        dist.barrier()
    if args.profile == "nsys":
        torch.cuda.cudart().cudaProfilerStop()
    if profiler:
        profiler.export_chrome_trace(str(out/f"trace-rank{rank}.json"))
        (out/f"operators-rank{rank}.txt").write_text(profiler.key_averages().table(
            sort_by="self_cuda_time_total" if device.type == "cuda" else "self_cpu_time_total", row_limit=100))
    if not torch.isfinite(loss.detach()):
        raise FloatingPointError("Nonfinite benchmark loss")
    result = {**vars(args), "rank": rank, "world_size": world, "global_batch": world*args.batch,
        "initialization_sha256": init_hash, "elapsed_seconds": float(max_elapsed),
        "local_elapsed_seconds": elapsed, "start_time_ns": started_ns, "end_time_ns": ended_ns,
        "tokens": args.steps*args.batch*world*meta["block_size"],
        "tokens_per_second": args.steps*args.batch*world*meta["block_size"]/float(max_elapsed),
        "gpu_hours_per_million_tokens": world*float(max_elapsed)/3600/(args.steps*args.batch*world*meta["block_size"]/1e6),
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0,
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(device) if device.type == "cuda" else 0}
    write_json(out/f"result-rank{rank}.json", result)
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
