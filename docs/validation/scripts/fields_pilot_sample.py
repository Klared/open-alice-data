"""Pilot of a field's rubric: draw 200 papers of its label sample for Haiku to label blind.

    python3 docs/validation/scripts/fields_pilot_sample.py photonics

Writes batches/ (50 papers each) and sample_map.json to docs/validation/fields/<field>/pilot/.
"""

import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
N, SEED = 100, 20261223
field = sys.argv[1]
out = ROOT / "docs" / "validation" / "fields" / field / "pilot"
for d in ("batches", "labels_haiku"):
    (out / d).mkdir(parents=True, exist_ok=True)

rnd = random.Random(SEED)
sample = [json.loads(line) for line in open(ROOT / "corpus" / "data" / f"{field}_label_sample.jsonl", encoding="utf-8")]
rows = [w for s in ("uniform", "targeted") for w in rnd.sample([x for x in sample if x["stratum"] == s], N)]
rnd.shuffle(rows)
mapping = {}
for k in range(0, len(rows), 50):
    with open(out / "batches" / f"batch_{k // 50 + 1:02d}.jsonl", "w", encoding="utf-8") as f:
        for j, w in enumerate(rows[k:k + 50], k + 1):
            item = f"{field[:2]}p_{j:04d}"
            mapping[item] = {"stratum": w["stratum"], "work_id": w["id"], "sample_item": w["item"]}
            f.write(json.dumps({"item": item, "year": w["year"], "title": w["title"], "abstract": w["abstract"]}, ensure_ascii=False) + "\n")
(out / "sample_map.json").write_text(json.dumps(mapping, indent=1) + "\n", encoding="utf-8")
print(f"{len(rows)} papers in {(len(rows) + 49) // 50} batches -> {out}")
