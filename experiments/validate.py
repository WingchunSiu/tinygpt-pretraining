"""Small CPU integration checks and full prepared-data integrity checks."""
import argparse
import json
import socket
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

from experiments.common import digest, write_json


def smoke():
    with tempfile.TemporaryDirectory(prefix="factorial-check-") as tmp:
        root = Path(tmp)
        for pool, blocks in (("small", 24), ("large", 120)):
            (root/pool).mkdir()
            for split in ("train", "val", "test"):
                count = (blocks if split == "train" else 9) * 8 + 1
                (np.arange(count) % 32).astype(np.uint16).tofile(root/pool/f"{split}.bin")
            write_json(root/pool/"meta.json", {"block_size": 8, "vocab_size": 32})
        write_json(root/"protocol.json", {"matched_steps": 9, "long_steps": 45,
                   "small_steps_per_epoch": 3, "large_steps_per_epoch": 15})
        for pool in ("small", "large"):
            cmd = [sys.executable, "-m", "experiments.train", "--data", str(root),
                   "--out", str(root/f"out-{pool}"), "--size", "tiny", "--pool", pool,
                   "--cpu-test", "--workers", "0"]
            if pool == "large":
                cmd.append("--long")
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
        configs = [json.loads((root/f"out-{p}"/"config.json").read_text()) for p in ("small", "large")]
        assert configs[0]["initialization_sha256"] == configs[1]["initialization_sha256"]
        for pool in ("small", "large"):
            state = torch.load(root/f"out-{pool}"/"matched.pt", weights_only=True)
            assert state["step"] == 9 and state["tokens"] == 9*8*8
            vals = [json.loads(s)["step"] for s in (root/f"out-{pool}"/"metrics.jsonl").read_text().splitlines()
                    if json.loads(s)["type"] == "validation" and json.loads(s)["step"] <= 9]
            assert vals == [3, 6, 9], vals
        final = torch.load(root/"out-large"/"last.pt", weights_only=True)
        assert final["step"] == 45
        assert (root/"out-large"/"epoch1.pt").exists()
        with socket.socket() as port_socket:
            port_socket.bind(("127.0.0.1", 0))
            port = port_socket.getsockname()[1]
        subprocess.run([sys.executable, "-m", "torch.distributed.run", "--master-addr=127.0.0.1",
            f"--master-port={port}", "--nproc_per_node=2",
            "--module", "experiments.benchmark", "--data", str(root/"large"), "--out", str(root/"ddp"),
            "--batch", "4", "--warmup", "2", "--steps", "3", "--cpu-test"], check=True, timeout=120)
        results = [json.loads((root/"ddp"/f"result-rank{i}.json").read_text()) for i in range(2)]
        assert all(r["tokens"] == 3*8*8 and r["world_size"] == 2 for r in results)
        assert results[0]["initialization_sha256"] == results[1]["initialization_sha256"]
    print("CPU integration checks passed: initialization, equal budgets, continuation, checkpoints, DDP", flush=True)


def check_data(root):
    root = Path(root)
    meta = {p: json.loads((root/p/"meta.json").read_text()) for p in ("small", "large")}
    for pool in meta:
        for split in ("train", "val", "test"):
            path = root/pool/f"{split}.bin"
            assert path.stat().st_size == 2*meta[pool]["num_tokens"][split]
            assert digest(path) == meta[pool]["sha256"][split]
    for split in ("val", "test"):
        assert meta["small"]["sha256"][split] == meta["large"]["sha256"][split]
    seen = set()
    counts = {p: dict.fromkeys(("train", "val", "test"), 0) for p in meta}
    for line in (root/"documents.jsonl").read_text().splitlines():
        doc = json.loads(line)
        assert doc["sha256"] not in seen, "Duplicate document across corpus/splits"
        seen.add(doc["sha256"])
        counts["large"][doc["split"]] += 1
        if doc["in_small"]:
            counts["small"][doc["split"]] += 1
    for p in counts:
        assert counts[p] == meta[p]["num_documents"]
    protocol = json.loads((root/"protocol.json").read_text())
    assert digest(root/"documents.jsonl") == protocol["document_manifest_sha256"]
    assert protocol["matched_steps"] == 3*((meta["small"]["num_tokens"]["train"]-1)//512//8)
    write_json(root/"validated.json", {"passed": True, "document_count": len(seen), "counts": counts})
    print("Shared holdouts, nested membership, checksums, exact document uniqueness verified", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data")
    args = parser.parse_args()
    check_data(args.data) if args.data else smoke()
