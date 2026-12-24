#!/usr/bin/env python3
"""Build the multi-field corpus: quantum + photonics + nanofabrication, one row per paper.

Reads the quantum corpus and, per new field, its candidates, classifier scores and Eikos labels. Writes
corpus/data/nordic_fields_works.jsonl with a manifest, and <field>_decisions.jsonl with the scores of every judged paper.

Each row gets `fields` (e.g. ["quantum", "photonics"]) and `field_evidence` (route and scores per new field). `p_core`
decides admission; `p_related` (CORE or PERIPHERAL) never does. Quantum rows are otherwise unchanged. The other rows carry
`quantum_included: false`, so split_nordic_corpus.py skips them.

    python fields_integrate.py --dry-run     # counts only
"""

import argparse
import collections
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from field_rubrics import NEW_FIELDS, QUESTIONS  # noqa: E402
from label_store import LabelStore, labeller_key, text_hash  # noqa: E402
from label_with_eikos import CUDA_MODEL  # noqa: E402
from swe_integrate import read_jsonl  # noqa: E402

DATA = HERE.parent / "corpus" / "data"
ADMISSION = DATA.parent / "config" / "field_admission.json"
QUANTUM = DATA / "sweden_quantum_works_with_swe.jsonl"
OUT = DATA / "nordic_fields_works.jsonl"


def decide(field, eikos_min_p, store):
    """Evidence of every admitted work, one row per judged candidate, and the thresholds used."""
    trained = json.loads((DATA / f"{field}_train_manifest.json").read_text(encoding="utf-8"))["thresholds"]
    accept, reject = trained["accept"], trained["reject"]
    key = labeller_key(CUDA_MODEL, QUESTIONS[field])
    with np.load(DATA / f"{field}_scores.npz") as z:
        scores = dict(zip(z["ids"].tolist(), zip(z["p_core"].tolist(), z["p_related"].tolist())))
    admitted, rows = {}, []
    for w in read_jsonl(DATA / f"{field}_pool.jsonl"):
        p_core, p_related = scores[w["id"]]
        route = hit = None
        if p_core >= accept:
            route, result = "classifier", "admitted: classifier"
        elif p_core < reject:
            result = "excluded: classifier"
        else:
            hit = store.get(w["id"], text_hash(w["display_name"], w["abstract"][:1400]), key)
            if hit is None:
                result = "excluded: uncertain, no Eikos label"
            elif hit["label"] == "CORE" and hit["probs"][0] >= eikos_min_p:
                route, result = "eikos", "admitted: Eikos"
            else:
                result = "excluded: Eikos"
        rounded = {"p_core": round(p_core, 4), "p_related": round(p_related, 4)}
        if route:
            admitted[w["id"]] = {"route": route, **rounded, "eikos_p_core": hit and hit["probs"][0]}
        rows.append({"id": w["id"], "year": w["publication_year"], "result": result, **rounded,
                     "eikos": hit and {"label": hit["label"], "probs": hit["probs"]}})
    for w in read_jsonl(DATA / f"{field}_title_only.jsonl"):
        admitted[w["id"]] = {"route": "title_only", "p_core": None, "p_related": None, "eikos_p_core": None}
    return admitted, rows, {"accept": accept, "reject": reject, "eikos_min_p": eikos_min_p}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    policy = json.loads(ADMISSION.read_text(encoding="utf-8"))
    store = LabelStore(DATA / "label_store.jsonl")
    evidence, report = {}, {}
    for field in NEW_FIELDS:
        evidence[field], rows, thresholds = decide(field, policy[field]["eikos_min_p"], store)
        outcomes = collections.Counter(r["result"] for r in rows)
        outcomes["admitted: title only"] = sum(e["route"] == "title_only" for e in evidence[field].values())
        report[field] = {"admitted": len(evidence[field]), "outcomes": dict(sorted(outcomes.items())), "thresholds": thresholds}
        if not args.dry_run:
            with open(DATA / f"{field}_decisions.jsonl", "w", encoding="utf-8") as f:
                f.writelines(json.dumps(r) + "\n" for r in rows)
    print(json.dumps(report, indent=2))
    if args.dry_run:
        return

    combos, written, sha = collections.Counter(), set(), hashlib.sha256()
    tmp = OUT.with_suffix(".jsonl.tmp")
    with open(tmp, "wb") as out:
        def emit(row, base=()):
            wid = row["id"]
            new = [f for f in NEW_FIELDS if wid in evidence[f]]
            row["fields"] = [*base, *new]
            row["field_evidence"] = {f: evidence[f][wid] for f in new}
            line = (json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8")
            out.write(line)
            sha.update(line)
            written.add(wid)
            combos["+".join(row["fields"])] += 1

        for row in read_jsonl(QUANTUM):
            assert row["id"] not in written, f"duplicate id in the quantum corpus: {row['id']}"
            emit(row, base=["quantum"])
        n_quantum = len(written)
        for field in NEW_FIELDS:
            for row in read_jsonl(DATA / f"nordic_{field}_candidate_union.jsonl"):
                if row["id"] in evidence[field] and row["id"] not in written:
                    row["quantum_included"] = False
                    emit(row)
    missing = {f: len(evidence[f].keys() - written) for f in NEW_FIELDS}
    assert not any(missing.values()), f"admitted works without a full record: {missing}"
    tmp.replace(OUT)

    manifest = {"schema_version": 1, "stage": "multi-field corpus", "works": len(written), "quantum_works": n_quantum,
                "works_by_field": {"quantum": n_quantum, **{f: len(evidence[f]) for f in NEW_FIELDS}},
                "works_by_field_combination": dict(sorted(combos.items())), "fields": report,
                "labeller": CUDA_MODEL, "output": OUT.name, "output_sha256": sha.hexdigest()}
    OUT.with_name("nordic_fields_works_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: manifest[k] for k in ("works", "works_by_field", "works_by_field_combination")}, indent=2))


if __name__ == "__main__":
    main()
