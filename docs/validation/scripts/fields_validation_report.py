"""Validation of a field: precision per admission route and an estimate of what it misses (Haiku's CORE = correct).

    python3 -I docs/validation/scripts/fields_validation_report.py photonics

The Eikos floor was raised after this sample was drawn: "eikos" is what the final floor keeps, "eikos_dropped" what it
removes. The floor was chosen on this sample, so the "eikos" figure is slightly optimistic.
"""

import collections
import json
import math
import sys
from pathlib import Path

field = sys.argv[1]
base = Path(__file__).resolve().parents[1] / "fields" / field
sample = json.loads((base / "sample_map.json").read_text(encoding="utf-8"))
haiku = {}
for path in sorted((base / "labels_haiku").glob("batch_*.json")):
    haiku.update({x["item"]: x["label"] for x in json.loads(path.read_text(encoding="utf-8"))})
final = sample.get("final_eikos_floor")
if final:
    before = [haiku[i] for i, x in sample["items"].items() if x["stratum"] == "eikos" and i in haiku]
    print(f"Eikos route before the floor was raised: {before.count('CORE')}/{len(before)} CORE")
    for x in sample["items"].values():
        if x["stratum"] == "eikos" and x["eikos_p_core"] < final["eikos_min_p"]:
            x["stratum"] = "eikos_dropped"
    sample["route_sizes"]["eikos_dropped"] = sample["route_sizes"]["eikos"] - final["papers_kept"]
    sample["route_sizes"]["eikos"] = final["papers_kept"]
missing = set(sample["items"]) - set(haiku)
print(f"{field}: {len(sample['items']) - len(missing)} of {len(sample['items'])} papers labelled")


def wilson(k, n, z=1.96):
    p, d = k / n, 1 + z * z / n
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (p + z * z / (2 * n) - half) / d, (p + z * z / (2 * n) + half) / d


core, total = {}, 0.0
print(f"\n{'route':22s}{'papers':>8s}{'sample':>8s}{'CORE':>7s}{'95 % interval':>17s}   PERIPHERAL / NOT")
for route in ("classifier", "eikos", "title_only", "eikos_dropped", "rejected_classifier", "rejected_eikos"):
    labels = collections.Counter(haiku[i] for i, x in sample["items"].items() if x["stratum"] == route and i in haiku)
    n = sum(labels.values())
    if not n:
        continue
    lo, hi = wilson(labels["CORE"], n)
    core[route] = [sample["route_sizes"][route] * x for x in (labels["CORE"] / n, lo, hi)]
    print(f"{route:22s}{sample['route_sizes'][route]:8d}{n:8d}{labels['CORE'] / n:7.0%}{f'{lo:.0%} to {hi:.0%}':>17s}"
          f"   {labels['PERIPHERAL']} / {labels['NOT']}")

admitted = [r for r in ("classifier", "eikos", "title_only") if r in core]
rejected = [r for r in ("eikos_dropped", "rejected_classifier", "rejected_eikos") if r in core]
found, lost = sum(core[r][0] for r in admitted), sum(core[r][0] for r in rejected)
size = sum(sample["route_sizes"][r] for r in admitted)
print(f"\nadmitted: {size} papers, about {found / size:.0%} CORE")
if rejected and found:
    worst = sum(core[r][2] for r in rejected)
    print(f"missed among judged papers: about {lost:.0f} CORE papers (at most about {worst:.0f}); "
          f"found: about {found / (found + lost):.0%} (at least about {found / (found + worst):.0%})")
    print("papers without a usable abstract that were left out are not part of this estimate")
