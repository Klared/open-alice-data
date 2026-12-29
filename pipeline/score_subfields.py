#!/usr/bin/env python3
"""Score papers against the subfield prototypes of their field(s), for inspection (docs/METHODOLOGY.md, section 3.7).

Each paper gets one cosine similarity per subfield of each of its fields. The scores are independent, so subfields overlap.
They are not probabilities, there is no threshold and no top label, and they play no part in field admission.

    python score_subfields.py --input works.jsonl --out-dir out/

A record's fields come from its `fields` list; records without that key (e.g. a candidate pool) take --field. To reuse
vectors stored by embed_full_corpus.py, pass --cache VECTORS IDS WORKS (repeatable), WORKS being the file they were
embedded from: a vector is used only if the paper's text there equals its text now. That cannot detect a WORKS file
rewritten after the vectors were made, so a sample of the reused vectors is also embedded again and compared.
"""

import argparse
import collections
import functools
import hashlib
import importlib.metadata
import json
import random
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from build_domain_specter import MAX_LENGTH, make_embedder, reconstruct_abstract  # noqa: E402
from embed_missing_npu import compile_buckets, embed as embed_static, load_texts, parse_buckets  # noqa: E402

CONFIG = HERE.parent / "corpus" / "config" / "subfield_prototypes.json"
PARITY_WORKS = 16
MIN_COSINE = 0.999
OPENVINO_BUCKETS = "128:16,256:16,512:8"


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def make_openvino_embedder(path, device, buckets=OPENVINO_BUCKETS):
    """The same CLS embeddings on the Intel NPU or iGPU, with the static shapes of embed_missing_npu.py."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(path)
    compiled = compile_buckets(path, device, parse_buckets(buckets), HERE / "caches" / f"ov_{device.lower()}_blobs")

    def embed(texts, desc="embedding"):
        encoded = tokenizer(list(texts), truncation=True, max_length=MAX_LENGTH)["input_ids"]
        return embed_static(texts, encoded, compiled, tokenizer.pad_token_id, label=desc)

    return embed, tokenizer, f"openvino:{device}"


def load_encoder(encoder, device=None):
    """The pinned snapshot from the local Hugging Face cache; nothing is downloaded."""
    from huggingface_hub import snapshot_download

    path = snapshot_download(encoder["model"], revision=encoder["revision"], local_files_only=True)
    embed, tokenizer, device = make_openvino_embedder(path, device) if device else make_embedder(path)
    return embed, tokenizer.sep_token, device


def unit_rows(matrix):
    """L2-normalized rows and a mask of the usable ones (finite and not zero)."""
    matrix = np.asarray(matrix, dtype=np.float64)
    norms = np.linalg.norm(matrix, axis=1)
    usable = np.isfinite(matrix).all(axis=1) & np.isfinite(norms) & (norms > 0)
    return matrix / np.where(usable, norms, 1.0)[:, None], usable


def build_prototypes(subfields, embed):
    """Per subfield, the mean of its normalized anchor vectors, renormalized. No instruction prefix, as for the papers."""
    anchors, usable = unit_rows(embed([a for s in subfields for a in s["anchors"]], desc="anchors"))
    if not usable.all():
        raise ValueError("an anchor vector is zero or not finite")
    ends = np.cumsum([len(s["anchors"]) for s in subfields])
    prototypes, usable = unit_rows([anchors[end - len(s["anchors"]):end].mean(axis=0) for s, end in zip(subfields, ends)])
    if not usable.all():
        raise ValueError("a prototype is zero or not finite")
    return prototypes


def load_prototypes(config, config_path, embed):
    """The vectors the config names, checked against their hash; without `vectors`, built from the anchors alone."""
    subfields = [s for field in config["fields"].values() for s in field]
    spec = config.get("vectors")
    if not spec:
        return build_prototypes(subfields, embed)
    path = Path(config_path).parent / spec["file"]
    if sha256(path) != spec["sha256"]:
        raise ValueError(f"{path} does not match the hash in the config; run build_subfield_prototypes.py")
    prototypes, usable = unit_rows(np.load(path, allow_pickle=False))
    if len(prototypes) != len(subfields) or not usable.all():
        raise ValueError(f"{path}: expected one usable vector per subfield")
    return prototypes


def read_records(path, default_field):
    records, seen = [], set()
    with open(path, encoding="utf-8") as f:
        for number, line in enumerate(f, 1):
            if not line.strip():
                continue
            work = json.loads(line)
            wid = work.get("id")
            if not wid or wid in seen:
                raise ValueError(f"{path}:{number}: missing or duplicate id {wid!r}")
            seen.add(wid)
            title = (work.get("display_name") or "").strip()
            abstract = (work.get("abstract") or reconstruct_abstract(work.get("abstract_inverted_index")) or "").strip()
            basis = ("title_abstract" if title and abstract else "title_only" if title
                     else "abstract_only" if abstract else "none")
            fields = work["fields"] if "fields" in work else [default_field] if default_field else []
            records.append({"id": wid, "text_basis": basis, "fields": fields or []})
    return records


def cached_vectors(caches, texts, sep, dim):
    """{id: vector} from caches whose source text still equals the current text, and what was rejected."""
    found, counts = {}, collections.Counter()
    for emb_path, ids_path, works_path in caches:
        ids = json.loads(Path(ids_path).read_text(encoding="utf-8"))
        matrix = np.load(emb_path, mmap_mode="r", allow_pickle=False)
        if matrix.ndim != 2 or len(ids) != matrix.shape[0] or matrix.shape[1] != dim:
            raise ValueError(f"{emb_path}: shape {matrix.shape} does not fit {len(ids)} ids of dimension {dim}")
        if len(set(ids)) != len(ids):
            raise ValueError(f"{ids_path}: duplicate ids")
        row = {w: i for i, w in enumerate(ids) if w in texts and w not in found}
        source = load_texts(works_path, sep, wanted=set(row))
        for wid, i in row.items():
            if wid not in source:
                counts["not in the cache's works file"] += 1
            elif source[wid] != texts[wid]:
                counts["text changed"] += 1
            else:
                found[wid] = np.array(matrix[i])
    return found, counts


def check_parity(found, texts, embed):
    pick = random.Random(0).sample(sorted(found), min(PARITY_WORKS, len(found)))
    if not pick:
        return None
    stored, usable = unit_rows([found[w] for w in pick])  # unusable ones are reported per paper as invalid_vector
    fresh, _ = unit_rows(embed([texts[w] for w in pick], desc="parity check"))
    cosines = (stored[usable] * fresh[usable]).sum(axis=1)
    if len(cosines) and not cosines.min() >= MIN_COSINE:
        raise ValueError(f"cached vectors differ from fresh ones (cosine {cosines.min():.5f} < {MIN_COSINE})")
    return round(float(cosines.min()), 6) if len(cosines) else None


def write_atomic(path, data):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


def run(input_path, out_dir, config_path=CONFIG, default_field=None, caches=(), encoder_loader=load_encoder):
    config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    by_field = config["fields"]
    subfields = [s for field in by_field.values() for s in field]
    subfield_ids = [s["id"] for s in subfields]
    if len(set(subfield_ids)) != len(subfield_ids) or not all(s["anchors"] for s in subfields):
        raise ValueError("subfield ids must be unique and every subfield needs anchors")

    records = read_records(input_path, default_field)
    embed, sep, device = encoder_loader(config["encoder"])
    prototypes = load_prototypes(config, config_path, embed)
    column = {sid: i for i, sid in enumerate(subfield_ids)}

    scorable = {r["id"] for r in records if r["text_basis"] != "none" and any(f in by_field for f in r["fields"])}
    texts = {w: t for w, t in load_texts(input_path, sep).items() if w in scorable}
    vectors, rejected = cached_vectors(caches, texts, sep, prototypes.shape[1])
    parity = check_parity(vectors, texts, embed)
    reused = set(vectors)
    missing = sorted(set(texts) - reused)
    if missing:
        vectors.update(zip(missing, embed([texts[w] for w in missing], desc="works")))

    lines, statuses = [], collections.Counter()
    for record in records:
        wid = record["id"]
        scores, source = None, None
        if record["text_basis"] == "none":
            status = "no_text"
        elif wid not in scorable:
            status = "no_scorable_field"
        else:
            unit, usable = unit_rows([vectors[wid]])
            source = "cache" if wid in reused else "encoded"
            if usable[0]:
                status = "scored"
                cosines = prototypes @ unit[0]
                scores = {s["id"]: round(float(cosines[column[s["id"]]]), 6)
                          for field in by_field if field in record["fields"] for s in by_field[field]}
            else:
                status = "invalid_vector"
        statuses[status] += 1
        lines.append(json.dumps({**record, "status": status, "vector_source": source, "cosine": scores},
                                ensure_ascii=False) + "\n")

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    scores_path, prototypes_path = out_dir / "subfield_scores.jsonl", out_dir / "subfield_prototypes.npy"
    ids_path = out_dir / "subfield_prototype_ids.json"
    write_atomic(scores_path, "".join(lines).encode("utf-8"))
    tmp = prototypes_path.with_name("subfield_prototypes.tmp.npy")
    np.save(tmp, prototypes.astype(np.float32))
    tmp.replace(prototypes_path)
    write_atomic(ids_path, (json.dumps(subfield_ids, indent=2) + "\n").encode("utf-8"))

    versions = {}
    for package in ("torch", "transformers", "numpy", "openvino"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    manifest = {
        "schema_version": 1,
        "score": "cosine similarity between paper vector and subfield prototype; not a probability; no threshold",
        "encoder": config["encoder"],
        "prototype_version": config["prototype_version"],
        "config": {"file": Path(config_path).name, "sha256": sha256(config_path)},
        "input": {"file": Path(input_path).name, "sha256": sha256(input_path), "default_field": default_field},
        "text_recipe": "title + sep token + abstract",
        "max_length": MAX_LENGTH,
        "pooling": "CLS token",
        "normalization": "L2 per paper vector and per prototype",
        "prototypes": config.get("vectors") or "renormalized mean of the normalized anchor vectors",
        "device": device,
        "versions": versions,
        "caches": [{"vectors": Path(e).name, "vectors_sha256": sha256(e), "ids_sha256": sha256(i),
                    "works_sha256": sha256(w)} for e, i, w in caches],
        "vectors": {"from_cache": len(reused), "encoded": len(missing), "cache_rejected": dict(rejected),
                    "parity_min_cosine": parity},
        "counts": {"works": len(records), "status": dict(sorted(statuses.items())),
                   "title_only": sum(r["text_basis"] == "title_only" for r in records)},
        "outputs": {p.name: sha256(p) for p in (scores_path, prototypes_path, ids_path)},
        "prototype_order": subfield_ids,
    }
    write_atomic(out_dir / "subfield_scores_manifest.json", (json.dumps(manifest, indent=2) + "\n").encode("utf-8"))
    return manifest


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--config", type=Path, default=CONFIG)
    ap.add_argument("--field", help="field of records that have no `fields` list")
    ap.add_argument("--cache", nargs=3, action="append", default=[], metavar=("VECTORS", "IDS", "WORKS"))
    ap.add_argument("--device", choices=("NPU", "GPU"), help="embed with OpenVINO (default: torch on CUDA or CPU)")
    args = ap.parse_args()
    manifest = run(args.input, args.out_dir, args.config, args.field, args.cache,
                   encoder_loader=functools.partial(load_encoder, device=args.device))
    print(json.dumps({"counts": manifest["counts"], "vectors": manifest["vectors"], "device": manifest["device"]}, indent=2))


if __name__ == "__main__":
    main()
