#!/usr/bin/env python3
"""Build the subfield prototype vectors from the anchors and the tagged papers (docs/METHODOLOGY.md, section 3.7).

    python build_subfield_prototypes.py [--device GPU]

A prototype is an equal mix of two unit vectors: the anchor prototype with part of the mean paper vector of its field
removed, and the direction of an L2 logistic regression separating the tagged papers from the others. Scores stay cosines.
Writes the .npy named in the config and records its sha256 there.
"""

import argparse
import json
from pathlib import Path

import numpy as np

import score_subfields as s

EVAL = s.HERE.parent / "docs" / "validation" / "subfields" / "eval"
LETTERS = {"photonics": "CISP", "nanofabrication": "DPMN"}  # in the order of the config's subfields


def logistic_direction(x, y, c, steps=100):
    """Weights of min 0.5|w|^2 + c * sum(balanced weight * log loss), intercept not penalised, by damped Newton."""
    a = np.hstack([x, np.ones((len(x), 1))])
    weight = c * np.where(y, len(y) / (2 * y.sum()), len(y) / (2 * (len(y) - y.sum())))
    penalty = np.r_[np.ones(x.shape[1]), 0.0]
    w = np.zeros(a.shape[1])

    def loss(w):
        z = a @ w
        return 0.5 * (penalty * w * w).sum() + (weight * (np.logaddexp(0, z) - y * z)).sum()

    for _ in range(steps):
        p = np.exp(-np.logaddexp(0, -(a @ w)))
        gradient = penalty * w + a.T @ (weight * (p - y))
        if np.abs(gradient).max() < 1e-8:
            return w[:-1]
        step = np.linalg.solve((a * (weight * p * (1 - p))[:, None]).T @ a + np.diag(penalty + 1e-12), gradient)
        size = 1.0
        while loss(w - size * step) > loss(w) - 1e-4 * size * gradient @ step and size > 1e-6:
            size /= 2
        w = w - size * step
    raise RuntimeError("logistic regression did not converge")


def combine(anchors, papers, tags, build):
    """One unit prototype per subfield; `tags` is a papers x subfields boolean matrix."""
    centred = s.unit_rows(anchors - build["centre_weight"] * s.unit_rows([papers.mean(axis=0)])[0])[0]
    if not (tags.any(axis=0) & ~tags.all(axis=0)).all():
        raise ValueError("every subfield needs tagged and untagged papers")
    learned = s.unit_rows([logistic_direction(papers, tags[:, k], build["C"]) for k in range(tags.shape[1])])[0]
    return s.unit_rows(build["anchor_weight"] * centred + (1 - build["anchor_weight"]) * learned)[0]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=s.CONFIG)
    ap.add_argument("--device", choices=("NPU", "GPU"))
    args = ap.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    embed, sep, _ = s.load_encoder(config["encoder"], args.device)
    prototypes = []
    for field, subfields in config["fields"].items():
        path = EVAL / f"{field}.jsonl"
        ids = [json.loads(line)["id"] for line in open(path, encoding="utf-8")]
        items = [json.loads(line)["item"] for line in open(path, encoding="utf-8")]
        tagged = json.loads((EVAL / f"{field}_opus.json").read_text(encoding="utf-8"))
        tags = np.array([[letter in tagged[i] for letter in LETTERS[field]] for i in items])
        texts = s.load_texts(path, sep)
        papers = s.unit_rows(embed([texts[w] for w in ids], desc=field))[0]
        prototypes.append(combine(s.build_prototypes(subfields, embed), papers, tags, config["build"]))
    out = args.config.parent / config["vectors"]["file"]
    np.save(out, np.vstack(prototypes).astype(np.float32))
    config["vectors"]["sha256"] = s.sha256(out)
    args.config.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out} ({config['vectors']['sha256']})")


if __name__ == "__main__":
    main()
