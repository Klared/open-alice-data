#!/usr/bin/env python3
"""Evaluate the subfield prototypes on the test papers (docs/METHODOLOGY.md, section 3.7).

    python subfields_eval.py [--device GPU]

Per subfield: ROC AUC against the Opus tags. Per pair of subfields: the Jaccard overlap of the tags, and of the same
number of top-scored papers per subfield (so no threshold is chosen), and the rank correlation of the two scores.
The first figures use anchors only, for comparison; the second the prototypes the scorer loads.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE.parents[1] / "pipeline"))
import score_subfields as s  # noqa: E402
from build_subfield_prototypes import EVAL, LETTERS  # noqa: E402


def auc(scores, positive):
    pos, neg = scores[positive], scores[~positive]
    return float(((pos[:, None] > neg[None, :]) + 0.5 * (pos[:, None] == neg[None, :])).mean())


def jaccard(a, b):
    return (a & b).sum() / max((a | b).sum(), 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", choices=("GPU", "NPU"))
    args = ap.parse_args()
    config = json.loads(s.CONFIG.read_text(encoding="utf-8"))
    embed, sep, _ = s.load_encoder(config["encoder"], args.device)
    shipped = s.load_prototypes(config, s.CONFIG, embed)
    data, start = {}, 0
    for field, subfields in config["fields"].items():
        path = EVAL / f"{field}_test.jsonl"
        rows = [json.loads(line) for line in open(path, encoding="utf-8")]
        tagged = json.loads((EVAL / f"{field}_opus.json").read_text(encoding="utf-8"))
        tags = np.array([[letter in tagged[r["item"]] for letter in LETTERS[field]] for r in rows])
        texts = s.load_texts(path, sep)
        papers = s.unit_rows(embed([texts[r["id"]] for r in rows], desc=field))[0]
        data[field] = (papers, tags, s.build_prototypes(subfields, embed), shipped[start:start + len(subfields)])
        start += len(subfields)
    for label, which in (("anchors only", 2), ("shipped", 3)):
        means = []
        print(f"== {label}")
        for field, values in data.items():
            papers, tags, names = values[0], values[1], [x["name"] for x in config["fields"][field]]
            scores = papers @ values[which].T
            top = np.zeros_like(tags)
            for k in range(tags.shape[1]):
                top[np.argsort(-scores[:, k])[:tags[:, k].sum()], k] = True
                means.append(auc(scores[:, k], tags[:, k]))
                print(f"{field} | {names[k]}: AUC {means[-1]:.3f} ({tags[:, k].sum()}/{len(tags)} tagged)")
            ranks = scores.argsort(axis=0).argsort(axis=0)
            corr = np.corrcoef(ranks.T)
            for i in range(tags.shape[1]):
                for j in range(i + 1, tags.shape[1]):
                    print(f"  {names[i]} x {names[j]}: Jaccard {jaccard(top[:, i], top[:, j]):.2f} "
                          f"(tags {jaccard(tags[:, i], tags[:, j]):.2f}), rank correlation {corr[i, j]:+.2f}")
        print(f"mean AUC {np.mean(means):.4f}")


if __name__ == "__main__":
    main()
