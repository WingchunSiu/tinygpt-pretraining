"""Single-GPU factorial arms, with exact shared token budgets and saved milestones."""
import argparse
import json
import math
import time
from pathlib import Path

import torch

from experiments.common import autocast, checkpoint, evaluate, loader, model_for, sync, write_json


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--size", choices=["16m", "124m", "tiny"], required=True)
    p.add_argument("--pool", choices=["small", "large"], required=True)
    p.add_argument("--long", action="store_true")
    p.add_argument("--cpu-test", action="store_true")
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()
    if args.long and (args.pool != "large" or args.size not in ("124m", "tiny")):
        raise ValueError("Only the larger-corpus 124M arm continues")
    if not args.cpu_test:
        assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    device = torch.device("cpu" if args.cpu_test else "cuda")
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = True
    root, out = Path(args.data), Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    protocol = json.loads((root/"protocol.json").read_text())
    metadata = json.loads((root/args.pool/"meta.json").read_text())
    model, init_hash = model_for(args.size, metadata, device=device)
    expected = {"16m": 16156416, "124m": 124046592}
    parameters = sum(x.numel() for x in model.parameters())
    if args.size in expected:
        assert parameters == expected[args.size]
    optimizer = model.configure_optimizers(0.1, 1e-4, (0.9, 0.95), device.type)
    batches = loader(root/args.pool, "train", workers=args.workers, shuffle=True)
    validation = loader(root/args.pool, "val", workers=args.workers)
    test = loader(root/args.pool, "test", workers=args.workers)
    matched = protocol["matched_steps"]
    final = protocol["long_steps"] if args.long else matched
    interval = protocol["small_steps_per_epoch"]
    large_epoch = protocol["large_steps_per_epoch"]
    milestones = {matched: "matched"}
    if args.long:
        milestones.update({large_epoch: "epoch1", 2*large_epoch: "epoch2", final: "epoch3"})
    write_json(out/"config.json", {**vars(args), "initialization_sha256": init_hash,
        "parameters": parameters, "protocol": protocol, "metadata": metadata,
        "learning_rate": 1e-4, "weight_decay": 0.1, "dtype": "bf16" if not args.cpu_test else "fp32",
        "torch": str(torch.__version__), "gpu": torch.cuda.get_device_name() if device.type == "cuda" else "cpu"})
    log = (out/"metrics.jsonl").open("x")
    def record(value):
        log.write(json.dumps(value) + "\n")
        log.flush()
        print(json.dumps(value), flush=True)
    best = best_matched = math.inf
    elapsed_train = 0.0
    step = epoch = 0
    token_per_step = 8 * metadata["block_size"]
    window_losses = []
    window_start = time.perf_counter()
    wall_start = window_start
    while step < final:
        epoch += 1
        for x, y in batches:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with autocast(device):
                _, loss = model(x, y)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            loss_value = float(loss.detach())
            if not math.isfinite(loss_value):
                raise FloatingPointError(f"Nonfinite loss at step {step+1}")
            window_losses.append(loss_value)
            step += 1
            evaluate_now = step % interval == 0 or step in milestones or step == final
            if step % 100 == 0 or evaluate_now:
                sync(device)
                duration = time.perf_counter() - window_start
                elapsed_train += duration
                record({"type": "train", "step": step, "epoch": epoch,
                    "tokens": step*token_per_step, "loss": sum(window_losses)/len(window_losses),
                    "tokens_per_second": len(window_losses)*token_per_step/duration,
                    "training_seconds": elapsed_train, "wall_seconds": time.perf_counter()-wall_start,
                    "peak_memory_bytes": torch.cuda.max_memory_allocated() if device.type == "cuda" else 0})
                window_losses = []
                window_start = time.perf_counter()
            if evaluate_now:
                val = evaluate(model, validation, device)
                record({"type": "validation", "step": step, "epoch": epoch,
                        "tokens": step*token_per_step, "loss": val, "perplexity": math.exp(val)})
                state = checkpoint(model, optimizer, metadata, args, step, step*token_per_step, val)
                if val < best:
                    best = val
                    torch.save(state, out/"best.pt")
                if step <= matched and val < best_matched:
                    best_matched = val
                    torch.save(state, out/"best-matched.pt")
                if step in milestones:
                    torch.save(state, out/f"{milestones[step]}.pt")
                if step == final:
                    torch.save(state, out/"last.pt")
                del state
                sync(device)
                window_start = time.perf_counter()
            if step == final:
                break
    # Test only the predeclared endpoints and validation-selected checkpoints.
    scores = {}
    for path in sorted(out.glob("*.pt")):
        state = torch.load(path, map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"])
        score = evaluate(model, test, device)
        scores[path.stem] = {"step": state["step"], "tokens": state["tokens"],
            "validation_loss": state["val_loss"], "test_loss": score, "test_perplexity": math.exp(score)}
        del state
    write_json(out/"test-results.json", scores)
    if not args.cpu_test:
        import tiktoken
        encoder = tiktoken.get_encoding("gpt2")
        state = torch.load(out/"best.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"])
        del state
        model.eval()
        prompts = ["Once upon a time", "The purpose of scientific research is", "To prepare a simple meal,",
                   "The city council announced", "A computer program can"]
        samples = []
        for prompt in prompts:
            torch.manual_seed(1337)
            x = torch.tensor([encoder.encode(prompt)], device=device)
            with autocast(device):
                result = model.generate(x, 100, temperature=0.8, top_k=200)
            samples.append({"prompt": prompt, "text": encoder.decode(result[0].tolist())})
        write_json(out/"samples.json", samples)
    write_json(out/"complete.json", {"steps": step, "tokens": step*token_per_step,
        "training_seconds": elapsed_train, "total_seconds": time.perf_counter()-wall_start})
    log.close()


if __name__ == "__main__":
    main()
