# Subfield scoring validation

Method and results: `docs/METHODOLOGY.md`, section 3.7.

| File | Content |
| --- | --- |
| `eval/<field>.jsonl` | 160 tuning papers per field (CORE by Haiku in the section 3.6 samples); the prototypes are built from these |
| `eval/<field>_test.jsonl` | the remaining CORE papers of those samples and pilots, used only for the final figures |
| `eval/<field>_opus.json` | Claude Opus tags for both, made blind to scores and to which file a paper is in |
| `sample.jsonl`, `subfield_*` | 17 hand-picked example papers, their scores, the prototypes and the manifest |

Rebuild the prototypes with `pipeline/build_subfield_prototypes.py [--device GPU]` and print the figures with
`../scripts/subfields_eval.py [--device GPU]`. The test papers have been used once; further tuning needs new ones.
The `split` values `dev` and `holdout` in the tuning files are from version 1.1.0; both are used for tuning now.
