#!/usr/bin/env python3
"""Draw the subfield evaluation set: CORE papers (Haiku) from the section 3.6 samples, at random, split dev / holdout."""

import glob
import json
import random
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
OUT = HERE / "subfields" / "eval"
PER_FIELD, DEV = 160, 100

used = {json.loads(line)["id"] for line in open(HERE / "subfields" / "sample.jsonl", encoding="utf-8")}
for field in ("photonics", "nanofabrication"):
    root = HERE / "fields" / field
    papers = {r["item"]: r for p in glob.glob(str(root / "batches" / "*.jsonl"))
              for r in map(json.loads, open(p, encoding="utf-8"))}
    core = {r["item"] for p in glob.glob(str(root / "labels_haiku" / "*.json"))
            for r in json.load(open(p, encoding="utf-8")) if r["label"] == "CORE"}
    ids = {k: v["work_id"] for k, v in json.load(open(root / "sample_map.json", encoding="utf-8"))["items"].items()}
    pick = random.Random(0).sample(sorted(i for i in core if ids[i] not in used and papers[i]["abstract"]), PER_FIELD)
    with open(OUT / f"{field}.jsonl", "w", encoding="utf-8") as f:
        for n, item in enumerate(pick):
            f.write(json.dumps({"id": ids[item], "item": item, "split": "dev" if n < DEV else "holdout",
                                "display_name": papers[item]["title"], "abstract": papers[item]["abstract"],
                                "fields": [field]}, ensure_ascii=False) + "\n")
