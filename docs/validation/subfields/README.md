# Subfield scoring validation

Method and results: `docs/METHODOLOGY.md`, section 3.7.

| File | Content |
| --- | --- |
| `eval/<field>.jsonl` | 160 papers labelled CORE by Haiku in the section 3.6 sample, drawn at random; `split` is `dev` (100) or `holdout` (60) |
| `eval/<field>_rater_{A,B}.json` | tags of two independent Sonnet raters who saw titles, abstracts and category definitions only |
| `sample.jsonl`, `subfield_*` | 17 hand-picked example papers, their scores, the prototypes and the manifest |

Draw the set again with `../scripts/subfields_eval_sample.py`; evaluate a configuration with
`../scripts/subfields_eval.py --config FILE [--device GPU]`. The holdout has been used once, so further tuning needs a
new one.
