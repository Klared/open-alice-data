#!/usr/bin/env python3
"""Embed works with bge-large-en-v1.5 on an NVIDIA GPU (or, slowly, the CPU).

The CUDA counterpart of embed_missing_npu.py: same text recipe, so vectors from both are interchangeable. It fills the
main cache by default; the options embed another set of works into its own files:

    python embed_full_corpus.py --works ../corpus/data/photonics_pool.jsonl \
        --target-emb ../corpus/data/photonics_pool_bge.npy --target-ids ../corpus/data/photonics_pool_bge_ids.json

A sample of the rescue pool is embedded first, and the run stops if it differs from the stored vectors. The main cache is
no reference for this: OpenAlex has edited texts since it was built. Finished chunks are saved, so a stopped run resumes.
"""

import argparse
import json
import random
import shutil
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from build_domain_specter import EMB_CACHE, IDS_CACHE, load_anchors_config, make_embedder  # noqa: E402
from embed_missing_npu import DEFAULT_WORKS, done_ids, load_texts, merge  # noqa: E402

CHUNK_SIZE = 4000
PARITY_WORKS = 200
MIN_COSINE = 0.999
REF_WORKS = DEFAULT_WORKS.with_name("rescue_pool.jsonl")
REF_EMB = DEFAULT_WORKS.with_name("rescue_pool_bge.npy")
REF_IDS = DEFAULT_WORKS.with_name("rescue_pool_bge_ids.json")


def unit(x):
    x = np.asarray(x, dtype=np.float32)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def check_parity(embed, sep):
    if not all(p.exists() for p in (REF_WORKS, REF_EMB, REF_IDS)):
        print("parity NOT checked: the rescue pool or its vectors are missing", flush=True)
        return
    row = {w: i for i, w in enumerate(json.load(open(REF_IDS, encoding="utf-8")))}
    pick = random.Random(0).sample(sorted(row), PARITY_WORKS)
    texts = load_texts(REF_WORKS, sep, wanted=set(pick))
    stored = unit(np.load(REF_EMB, mmap_mode="r")[[row[w] for w in pick]])
    cos = (stored * unit(embed([texts[w] for w in pick], desc="parity check"))).sum(axis=1)
    print(f"parity with the rescue pool: cosine min {cos.min():.5f}, mean {cos.mean():.5f}", flush=True)
    if cos.min() < MIN_COSINE:
        sys.exit(f"cosine below {MIN_COSINE}: these vectors would not be interchangeable with the stored ones")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--works", type=Path, default=DEFAULT_WORKS)
    ap.add_argument("--target-emb", type=Path, default=Path(EMB_CACHE))
    ap.add_argument("--target-ids", type=Path, default=Path(IDS_CACHE))
    args = ap.parse_args()

    from transformers import AutoTokenizer

    model_name, _tau, _anchors = load_anchors_config()
    sep = AutoTokenizer.from_pretrained(model_name).sep_token
    texts = load_texts(args.works, sep)
    parts_dir = args.target_emb.with_suffix(".parts")
    done = done_ids(parts_dir)
    if args.target_ids.exists():
        done.update(json.load(open(args.target_ids, encoding="utf-8")))
    # similar lengths together, so little padding
    missing = sorted((w for w in texts if w not in done), key=lambda w: (-len(texts[w]), w))
    print(f"{len(texts)} works | {len(missing)} to embed", flush=True)

    if missing:
        embed, _tokenizer, _device = make_embedder(model_name)
        check_parity(embed, sep)
        parts_dir.mkdir(parents=True, exist_ok=True)
        n_parts = len(list(parts_dir.glob("part_*.npz")))
        for k, i in enumerate(range(0, len(missing), CHUNK_SIZE), n_parts):
            chunk = missing[i:i + CHUNK_SIZE]
            vectors = embed([texts[w] for w in chunk], desc=f"{i + len(chunk)}/{len(missing)}")
            tmp = parts_dir / "unfinished.npz"
            np.savez(tmp, ids=np.array(chunk), emb=vectors)
            tmp.replace(parts_dir / f"part_{k:05d}.npz")

    if parts_dir.exists():
        merge(args.target_emb, args.target_ids, parts_dir)
        shutil.rmtree(parts_dir)


if __name__ == "__main__":
    main()
