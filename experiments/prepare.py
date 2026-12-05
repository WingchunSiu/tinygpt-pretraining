"""One pinned, deduplicated corpus with nested training sets and shared holdouts."""
import argparse
import hashlib
import json
import os
import random
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import tiktoken
from datasets import load_dataset
from huggingface_hub import HfApi

from experiments.common import digest, write_json


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", required=True)
    p.add_argument("--train-docs", type=int, default=98000)
    p.add_argument("--small-docs", type=int, default=9800)
    p.add_argument("--heldout-docs", type=int, default=1000)
    args = p.parse_args()
    root = Path(args.output)
    if root.exists():
        raise FileExistsError(f"Refusing to overwrite {root}")
    stage = root.with_name(root.name + ".preparing")
    stage.mkdir(parents=True, exist_ok=False)
    for name in ("small", "large"):
        (stage/name).mkdir()
    repo = "Skylion007/openwebtext"
    revision = HfApi().dataset_info(repo).sha
    tokenizer = tiktoken.get_encoding("gpt2")
    stream = load_dataset(repo, revision=revision, split="train", streaming=True)
    stream = stream.shuffle(seed=1337, buffer_size=10000)
    selected = set(random.Random(7331).sample(range(args.train_docs), args.small_docs))
    seen = set()
    counts = {name: {split: 0 for split in ("train", "val", "test")} for name in ("small", "large")}
    docs = {name: dict.fromkeys(("train", "val", "test"), 0) for name in counts}
    total = args.train_docs + 2 * args.heldout_docs
    accepted = duplicates = 0
    with ExitStack() as stack:
        files = {split: stack.enter_context((stage/"large"/f"{split}.bin").open("wb"))
                 for split in ("train", "val", "test")}
        small = stack.enter_context((stage/"small"/"train.bin").open("wb"))
        manifest = stack.enter_context((stage/"documents.jsonl").open("w"))
        for source_index, example in enumerate(stream):
            text = example["text"]
            sha = hashlib.sha256(text.encode()).hexdigest()
            if sha in seen:
                duplicates += 1
                continue
            seen.add(sha)
            split = "train" if accepted < args.train_docs else (
                "val" if accepted < args.train_docs + args.heldout_docs else "test")
            tokens = np.asarray(tokenizer.encode_ordinary(text) + [tokenizer.eot_token], dtype=np.uint16)
            tokens.tofile(files[split])
            counts["large"][split] += len(tokens)
            docs["large"][split] += 1
            in_small = split != "train" or accepted in selected
            if split == "train" and in_small:
                tokens.tofile(small)
                counts["small"][split] += len(tokens)
                docs["small"][split] += 1
            manifest.write(json.dumps({"source_index": source_index, "sha256": sha,
                                        "split": split, "in_small": in_small, "tokens": len(tokens)}) + "\n")
            accepted += 1
            if accepted % 1000 == 0:
                print(json.dumps({"accepted_documents": accepted, "duplicates_removed": duplicates}), flush=True)
            if accepted == total:
                break
    if accepted != total:
        raise RuntimeError(f"Source exhausted at {accepted}/{total}")
    for split in ("val", "test"):
        os.link(stage/"large"/f"{split}.bin", stage/"small"/f"{split}.bin")
        counts["small"][split] = counts["large"][split]
        docs["small"][split] = docs["large"][split]
    for name in counts:
        write_json(stage/name/"meta.json", {
            "tokenizer": "tiktoken", "encoding": "gpt2", "vocab_size": 50257,
            "block_size": 512, "dataset": repo, "revision": revision, "seed": 1337,
            "num_tokens": counts[name], "num_documents": docs[name],
            "sha256": {split: digest(stage/name/f"{split}.bin") for split in counts[name]}})
    small_steps = ((counts["small"]["train"] - 1) // 512) // 8
    large_steps = ((counts["large"]["train"] - 1) // 512) // 8
    if small_steps < 1 or large_steps < 3 * small_steps:
        raise ValueError("Invalid training pool sizes")
    write_json(stage/"protocol.json", {"revision": revision, "seed": 1337,
        "data_seed": 7331, "global_batch": 8, "block_size": 512,
        "small_steps_per_epoch": small_steps, "large_steps_per_epoch": large_steps,
        "matched_steps": 3*small_steps, "long_steps": 3*large_steps,
        "matched_tokens": 3*small_steps*8*512, "long_tokens": 3*large_steps*8*512,
        "duplicates_removed": duplicates, "document_manifest_sha256": digest(stage/"documents.jsonl")})
    stage.rename(root)
    print((root/"protocol.json").read_text(), flush=True)


if __name__ == "__main__":
    main()
