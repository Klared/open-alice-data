"""Validation of a field: draw the papers that Haiku labels blind, per admission route plus rejected ones.

    python3 docs/validation/scripts/fields_validation_sample.py photonics

Leaves out the pilot papers, because the thresholds were chosen on them. Run `make fields-integrate` first.
Writes batches/ (50 papers each) and sample_map.json to docs/validation/fields/<field>/.
"""

import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SEED = 20261224
STRATA = {
    "classifier": ("admitted: classifier", 100),
    "eikos": ("admitted: Eikos", 100),
    "rejected_classifier": ("excluded: classifier", 50),
    "rejected_eikos": ("excluded: Eikos", 50),
}
field = sys.argv[1]
data = ROOT / "corpus" / "data"
out = ROOT / "docs" / "validation" / "fields" / field


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


pilot = {x["work_id"] for x in json.loads((out / "pilot" / "sample_map.json").read_text(encoding="utf-8")).values()}
decisions = [d for d in read_jsonl(data / f"{field}_decisions.jsonl") if d["id"] not in pilot]
title_only = read_jsonl(data / f"{field}_title_only.jsonl")
rnd = random.Random(SEED)
chosen, sizes = {}, {}
for stratum, (result, n) in STRATA.items():
    ids = sorted(d["id"] for d in decisions if d["result"] == result)
    sizes[stratum] = len(ids)
    chosen.update(dict.fromkeys(rnd.sample(ids, min(n, len(ids))), stratum))
ids = sorted(w["id"] for w in title_only)
sizes["title_only"] = len(ids)
chosen.update(dict.fromkeys(rnd.sample(ids, min(100, len(ids))), "title_only"))

works = {w["id"]: w for w in read_jsonl(data / f"{field}_pool.jsonl") + title_only if w["id"] in chosen}
order = sorted(chosen)
rnd.shuffle(order)
for d in ("batches", "labels_haiku"):
    (out / d).mkdir(parents=True, exist_ok=True)
mapping = {}
for k in range(0, len(order), 50):
    with open(out / "batches" / f"batch_{k // 50 + 1:02d}.jsonl", "w", encoding="utf-8") as f:
        for j, i in enumerate(order[k:k + 50], k + 1):
            item, w = f"{field[:2]}v_{j:04d}", works[i]
            mapping[item] = {"stratum": chosen[i], "work_id": i}
            f.write(json.dumps({"item": item, "year": w["publication_year"], "title": w["display_name"],
                                "abstract": (w.get("abstract") or "")[:1400]}, ensure_ascii=False) + "\n")
(out / "sample_map.json").write_text(json.dumps({"route_sizes": sizes, "items": mapping}, indent=1) + "\n", encoding="utf-8")
print(f"{field}: {len(order)} papers in {(len(order) + 49) // 50} batches | route sizes {sizes}")
