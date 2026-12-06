import hashlib
import json
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from data.dataset import TokenDataset
from model import GPT, GPTConfig


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2) + "\n")


def model_for(size, metadata, seed=1337, device="cpu"):
    torch.manual_seed(seed)
    layers, heads, width = {"16m": (4, 4, 256), "124m": (12, 12, 768),
                            "tiny": (1, 2, 16)}[size]
    config = GPTConfig(vocab_size=metadata["vocab_size"], block_size=metadata["block_size"],
                       n_layer=layers, n_head=heads, n_embd=width)
    model = GPT(config)
    h = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        h.update(name.encode())
        h.update(tensor.detach().numpy().tobytes())
    return model.to(device), h.hexdigest()


def autocast(device):
    return torch.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else nullcontext()


def loader(root, split, batch=8, workers=2, shuffle=False, seed=7331):
    dataset = TokenDataset(root, split, json.loads((Path(root)/"meta.json").read_text())["block_size"])
    return DataLoader(dataset, batch_size=batch, shuffle=shuffle,
                      drop_last=split == "train", num_workers=workers,
                      pin_memory=torch.cuda.is_available(), persistent_workers=workers > 0,
                      generator=torch.Generator().manual_seed(seed))


@torch.no_grad()
def evaluate(model, batches, device):
    model.eval()
    total, count = 0.0, 0
    for x, y in batches:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with autocast(device):
            _, loss = model(x, y)
        total += float(loss) * x.numel()
        count += x.numel()
    model.train()
    if not count:
        raise ValueError("Empty evaluation split")
    return total / count


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def checkpoint(model, optimizer, metadata, args, step, tokens, val_loss):
    return {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "model_config": asdict(model.config), "metadata": metadata,
            "train_args": vars(args), "step": step, "tokens": tokens, "val_loss": val_loss}
