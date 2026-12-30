#!/usr/bin/env python3
"""Fit the 2-D UMAP of the papers of photonics or nanofabrication, by the recipe of the Quantum one (build_work_umap.py).

    python build_field_umap.py vectors --works nordic_fields_works.jsonl --cache VECTORS IDS WORKS ... --out DIR [--device GPU]
    python build_field_umap.py fit --field photonics --out DIR

`vectors` gathers one bge-large-en-v1.5 vector per paper with a title or abstract. It takes the stored one when the
paper's text has not changed since (as score_subfields.py does) and embeds the others with the local model. `fit` places
all papers of one field together, so a paper has one position whoever's profile it is in. The two steps are apart because
OpenVINO and umap-learn live in different environments.

Output, for export_field_people.py: DIR/work_umap_<field>.npz, in the form of caches/work_umap.npz, and a manifest.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build_work_umap as recipe  # noqa: E402
import score_subfields as scoring  # noqa: E402
from export_shards import read_field_works  # noqa: E402


def gather_vectors(works, fields, caches, out, encoder, encoder_loader=scoring.load_encoder):
    """Write DIR/vectors_<field>.npz for each field and return how many vectors came from where."""
    embed, sep, _ = encoder_loader(encoder)
    texts, members = {}, {field: [] for field in fields}
    for work in read_field_works(works, fields):
        title = work.get("display_name") or ""
        abstract = work.get("abstract") or scoring.reconstruct_abstract(work.get("abstract_inverted_index")) or ""
        if not title.strip() and not abstract.strip():
            continue
        texts[work["id"]] = f"{title}{sep}{abstract}"
        for field in set(fields) & set(work["fields"]):
            members[field].append(work["id"])
    dim = np.load(caches[0][0], mmap_mode="r").shape[1] if caches else 0
    vectors, rejected = scoring.cached_vectors(caches, texts, sep, dim)
    parity = scoring.check_parity(vectors, texts, embed)
    reused, missing = len(vectors), sorted(texts.keys() - vectors.keys())
    if missing:
        vectors.update(zip(missing, embed([texts[w] for w in missing], desc="works")))
    Path(out).mkdir(parents=True, exist_ok=True)
    for field, wids in members.items():
        wids.sort()  # the fit does not depend on the order of the file
        np.savez(Path(out) / f"vectors_{field}.npz", ids=np.array(wids), x=np.array([vectors[w] for w in wids], dtype=np.float32))
    return {"papers": {f: len(w) for f, w in members.items()}, "from_cache": reused, "embedded": len(missing),
            "cache_rejected": dict(rejected), "parity_min_cosine": parity}


def fit(field, out):
    import umap

    stored = np.load(Path(out) / f"vectors_{field}.npz")
    ids, x = stored["ids"], stored["x"]
    usable = np.isfinite(x).all(axis=1) & (np.abs(x).sum(axis=1) > 0)
    ids = ids[usable]
    xy, explained = recipe.project(x[usable])
    np.savez_compressed(Path(out) / f"work_umap_{field}.npz", ids=ids, xy=xy.astype(np.float32))
    manifest = {"field": field, "works": len(ids), "pca_dims": recipe.PCA_DIMS, "pca_explained_variance": round(explained, 4),
                "n_neighbors": recipe.N_NEIGHBORS, "min_dist": recipe.MIN_DIST, "spread": recipe.SPREAD, "metric": "cosine",
                "seed": recipe.SEED, "umap_learn": umap.__version__}
    (Path(out) / f"work_umap_{field}_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main():
    config = json.loads(scoring.CONFIG.read_text(encoding="utf-8"))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    steps = ap.add_subparsers(dest="step", required=True)
    gather = steps.add_parser("vectors")
    gather.add_argument("--works", type=Path, required=True)
    gather.add_argument("--cache", nargs=3, action="append", default=[], metavar=("VECTORS", "IDS", "WORKS"))
    gather.add_argument("--device", choices=("NPU", "GPU"), help="embed with OpenVINO (default: torch on CUDA or CPU)")
    place = steps.add_parser("fit")
    place.add_argument("--field", choices=list(config["fields"]), required=True)
    for step in (gather, place):
        step.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.step == "fit":
        report = fit(args.field, args.out)
    else:
        report = gather_vectors(args.works, list(config["fields"]), args.cache, args.out, config["encoder"],
                                lambda encoder: scoring.load_encoder(encoder, args.device))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
