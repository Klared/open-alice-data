"""Pilot of a field's rubric: agreement between Eikos and the blind Haiku labels, with a bootstrap interval.

    python3 -I docs/validation/scripts/fields_pilot_report.py photonics

Benchmark, the quantum rubric on 500 papers: agreement 80.8 %, kappa 0.71.
"""

import collections
import json
import random
import sys
from pathlib import Path

LABELS = ["CORE", "PERIPHERAL", "NOT"]
field = sys.argv[1]
base = Path(__file__).resolve().parents[1] / "fields" / field / "pilot"


def kappa(pairs, labels):
    n = len(pairs)
    observed = sum(a == b for a, b in pairs) / n
    left, right = collections.Counter(a for a, _ in pairs), collections.Counter(b for _, b in pairs)
    expected = sum(left[x] / n * right[x] / n for x in labels)
    return observed, (observed - expected) / (1 - expected) if expected < 1 else float("nan")


strata = json.loads((base / "sample_map.json").read_text(encoding="utf-8"))
haiku = {}
for path in sorted((base / "labels_haiku").glob("batch_*.json")):
    haiku.update({x["item"]: x["label"] for x in json.loads(path.read_text(encoding="utf-8"))})
eikos = {x["item"]: x for x in json.loads((base / "eikos_labels.json").read_text(encoding="utf-8"))}
items = [i for i in strata if i in haiku and i in eikos]
print(f"{field}: {len(items)} of {len(strata)} papers labelled by both")

pairs = [(haiku[i], eikos[i]["label"]) for i in items]
agreement, k = kappa(pairs, LABELS)
rnd = random.Random(0)
boot = sorted(kappa([rnd.choice(pairs) for _ in pairs], LABELS) for _ in range(2000))
kappas = sorted(b[1] for b in boot)
print(f"agreement {agreement:.1%} (95 % interval {boot[50][0]:.1%} to {boot[1949][0]:.1%}), "
      f"kappa {k:.2f} ({kappas[50]:.2f} to {kappas[1949]:.2f})")
binary = [(a == "CORE", b == "CORE") for a, b in pairs]
agreement, k = kappa(binary, [True, False])
print(f"CORE or not: agreement {agreement:.1%}, kappa {k:.2f}")

print("\nrows Haiku, columns Eikos " + "".join(f"{x:>12s}" for x in LABELS))
table = collections.Counter(pairs)
for a in LABELS:
    print(f"{a:>25s} " + "".join(f"{table[(a, b)]:>12d}" for b in LABELS))
for s in ("uniform", "targeted"):
    ks = [i for i in items if strata[i]["stratum"] == s]
    print(f"{s}: CORE share Haiku {sum(haiku[i] == 'CORE' for i in ks) / len(ks):.0%}, "
          f"Eikos {sum(eikos[i]['label'] == 'CORE' for i in ks) / len(ks):.0%} (n={len(ks)})")

print("\nHaiku says CORE, by Eikos P(CORE)")
for lo, hi in ((0, 0.2), (0.2, 0.5), (0.5, 0.6), (0.6, 0.7), (0.7, 0.8), (0.8, 1.01)):
    ks = [i for i in items if lo <= eikos[i]["probs"][0] < hi]
    if ks:
        print(f"  [{lo:.1f}, {min(hi, 1):.1f}): {sum(haiku[i] == 'CORE' for i in ks) / len(ks):4.0%} of {len(ks)}")
