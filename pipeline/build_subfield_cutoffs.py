#!/usr/bin/env python3
"""Learn a provisional score cutoff per subfield from the tagged tuning papers (docs/METHODOLOGY.md, section 3.7).

    python build_subfield_cutoffs.py --texts WORKS.jsonl [...] [--device GPU]

A paper belongs to every subfield whose cutoff its cosine reaches: none, one or several. A cutoff is where as many
tuning papers score above it as carry the tag. Papers are scored by prototypes built without them (five folds), because
the shipped prototypes have seen their tags; the cutoff is the median over SEEDS ways of making the folds. The test
papers play no part in it and are only used to report how well the result agrees with their tags.

The tagged files cut abstracts at 1,400 characters, but the corpus is scored on whole ones, so --texts names the files
(the corpus, the candidate pools) with the whole text. Prototypes are still built from the cut text, as the shipped ones.
Writes corpus/config/subfield_membership.json. Rerun it whenever the prototypes change.
"""

import argparse
import json

import numpy as np

import build_subfield_prototypes as b
import score_subfields as s

OUT = s.CONFIG.with_name("subfield_membership.json")
VERSION = "1.0.0"
SEEDS, FOLDS = 20, 5


def cutoff(scores, tagged):
    """Halfway between the last of the n best scores and the next one, n being the number of tagged papers."""
    order, n = np.sort(scores)[::-1], int(tagged.sum())
    return (order[n - 1] + order[n]) / 2


def out_of_fold(anchors, papers, whole, tags, build, seed):
    """Scores of each paper by prototypes that have not seen its tags. Folds are spread over the tag combinations.

    `papers` build the prototypes and `whole`, the same papers with their whole text, are scored."""
    order = np.random.default_rng(seed).permutation(len(papers))
    order = order[np.argsort((tags @ (2 ** np.arange(tags.shape[1])))[order], kind="stable")]
    fold = np.empty(len(papers), dtype=int)
    fold[order] = np.arange(len(papers)) % FOLDS
    # The prototypes never leave the span of the papers and anchors, so working there is exact and much faster.
    basis = np.linalg.qr(np.vstack([papers, anchors]).T)[0]
    papers, anchors, whole = papers @ basis, anchors @ basis, whole @ basis
    scores = np.empty(tags.shape)
    for k in range(FOLDS):
        held = fold == k
        scores[held] = whole[held] @ b.combine(anchors, papers[~held], tags[~held], build).T
    return scores


def learn(anchors, papers, whole, tags, build):
    runs = [out_of_fold(anchors, papers, whole, tags, build, seed) for seed in range(SEEDS)]
    return np.median([[cutoff(run[:, k], tags[:, k]) for k in range(tags.shape[1])] for run in runs], axis=0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--texts", type=s.Path, nargs="+", required=True, help="JSONL files with the whole abstracts")
    ap.add_argument("--device", choices=("NPU", "GPU"))
    args = ap.parse_args()
    config = json.loads(s.CONFIG.read_text(encoding="utf-8"))
    embed, sep, _ = s.load_encoder(config["encoder"], args.device)
    shipped, start, subfields_out = s.load_prototypes(config, s.CONFIG, embed), 0, {}

    paths = {(field, suffix): b.EVAL / f"{field}{suffix}.jsonl" for field in config["fields"] for suffix in ("", "_test")}
    cut_texts = {w: t for path in paths.values() for w, t in s.load_texts(path, sep).items()}
    whole_texts = {}
    for path in args.texts:
        whole_texts.update(s.load_texts(path, sep, wanted=set(cut_texts) - set(whole_texts)))
    if set(whole_texts) != set(cut_texts):
        raise ValueError(f"--texts lacks {len(set(cut_texts) - set(whole_texts))} of {len(cut_texts)} tagged papers")

    def load(field, suffix, texts):
        rows = [json.loads(line) for line in open(paths[field, suffix], encoding="utf-8")]
        tagged = json.loads((b.EVAL / f"{field}_opus.json").read_text(encoding="utf-8"))
        return (s.unit_rows(embed([texts[r["id"]] for r in rows], desc=field + suffix))[0],
                np.array([[letter in tagged[r["item"]] for letter in b.LETTERS[field]] for r in rows]))

    for field, subfields in config["fields"].items():
        papers, tags = load(field, "", cut_texts)
        whole, _ = load(field, "", whole_texts)
        cutoffs = learn(s.build_prototypes(subfields, embed), papers, whole, tags, config["build"]).round(4)
        test, truth = load(field, "_test", whole_texts)
        chosen = test @ shipped[start:start + len(subfields)].T >= cutoffs
        start += len(subfields)
        for k, subfield in enumerate(subfields):
            subfields_out[subfield["id"]] = {
                "cutoff": float(cutoffs[k]), "tuning_tagged": int(tags[:, k].sum()),
                "test": {"papers": len(truth), "tagged": int(truth[:, k].sum()), "admitted": int(chosen[:, k].sum()),
                         "both": int((chosen[:, k] & truth[:, k]).sum())}}
    policy = {
        "policy": "tag-rate-cutoff",
        "version": VERSION,
        "provisional": True,
        "rule": "A paper with an abstract belongs to every subfield of its fields whose cutoff its score reaches: none, one "
                "or several. Papers with only a title are scored but not assigned.",
        "note": "Scores are not probabilities. The tags come from one language model. Written by "
                "pipeline/build_subfield_cutoffs.py; test counts are a check and set nothing.",
        "prototype_version": config["prototype_version"],
        "vectors_sha256": config["vectors"]["sha256"],
        "subfields": subfields_out,
    }
    OUT.write_text(json.dumps(policy, indent=2) + "\n", encoding="utf-8")
    for sid, x in subfields_out.items():
        t = x["test"]
        print(f"{sid}: cutoff {x['cutoff']}, test {t['both']} right of {t['admitted']} admitted, {t['tagged']} tagged")


if __name__ == "__main__":
    main()
