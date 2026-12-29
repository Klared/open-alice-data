#!/usr/bin/env python3
"""Evaluate subfield prototypes against two blind raters (see docs/validation/subfields/README.md).

    python subfields_eval.py [--config CONFIG] [--split dev|holdout] [--device GPU] [--errors N]

A paper is a positive for a subfield when both raters tagged it, a negative when neither did, and left out when they
disagree. The metric is the ROC AUC of the cosine per subfield, so no threshold is involved.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
EVAL = HERE / "subfields" / "eval"
sys.path.insert(0, str(HERE.parents[1] / "pipeline"))
import score_subfields as s  # noqa: E402

LETTERS = {"photonics": dict(zip("CISP", ("communication", "imaging", "sensing_metrology", "materials_processing"))),
           "nanofabrication": dict(zip("DPMN", ("deposition_growth", "patterning_transfer",
                                                "characterization_metrology", "integration_packaging")))}


def auc(scores, positive):
    pos, neg = scores[positive], scores[~positive]
    return float(((pos[:, None] > neg[None, :]) + 0.5 * (pos[:, None] == neg[None, :])).mean())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=s.CONFIG)
    ap.add_argument("--split", choices=("dev", "holdout"), default="dev")
    ap.add_argument("--device", choices=("GPU", "NPU"))
    ap.add_argument("--errors", type=int, default=0, help="list the N worst-ranked papers per subfield (dev only)")
    args = ap.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    embed, sep, _ = s.load_encoder(config["encoder"], args.device)
    means = []
    for field, letters in LETTERS.items():
        path = EVAL / f"{field}.jsonl"
        papers = [json.loads(line) for line in open(path, encoding="utf-8")]
        raters = [json.loads((EVAL / f"{field}_rater_{r}.json").read_text(encoding="utf-8")) for r in "AB"]
        # paper vectors do not depend on the prototypes: embed once per input file and encoder revision
        cache = s.HERE / "caches" / f"subfield_eval_{s.sha256(path)[:12]}_{config['encoder']['revision'][:8]}.npy"
        if not cache.exists():
            texts = s.load_texts(path, sep)
            cache.parent.mkdir(exist_ok=True)
            np.save(cache, s.unit_rows(embed([texts[p["id"]] for p in papers], desc=field))[0])
        keep = [i for i, p in enumerate(papers) if p["split"] == args.split]
        vectors = np.load(cache)[keep]
        cosines = vectors @ s.build_prototypes(config["fields"][field], embed).T
        for column, (letter, name) in enumerate(letters.items()):
            assert config["fields"][field][column]["id"] == f"{field}.{name}"
            a, b = (np.array([letter in r[papers[i]["item"]] for i in keep]) for r in raters)
            agreed = a == b
            values, positive = cosines[agreed, column], a[agreed]
            agreement = agreed.mean()
            chance = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
            score = auc(values, positive)
            means.append(score)
            print(f"{field}.{name:28s} AUC {score:.3f}  positives {positive.sum():3d}/{len(positive):3d}  "
                  f"rater kappa {(agreement - chance) / (1 - chance):.2f}")
            if args.errors and args.split == "dev":
                items = [papers[i] for i, ok in zip(keep, agreed) if ok]
                order = np.argsort(-values)
                false_high = [j for j in order if not positive[j]][:args.errors]
                missed = [j for j in order[::-1] if positive[j]][:args.errors]
                for tag, rows in (("scored high, not tagged", false_high), ("tagged, scored low", missed)):
                    for j in rows:
                        print(f"    {tag}: {values[j]:.3f} {items[j]['display_name'][:110]}")
    print(f"mean AUC ({args.split}) {np.mean(means):.4f}")


if __name__ == "__main__":
    main()
