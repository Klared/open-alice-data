#!/usr/bin/env python3
"""List the candidates of a new field that get judged from their title and abstract (docs/METHODOLOGY.md, section 3.6).

Every candidate that passes the record gates goes to corpus/data/<field>_pool.jsonl. Works without a usable abstract go to
<field>_title_only.jsonl if their primary topic is an explicit topic of the field and their title has a field term;
otherwise they are left out.

    python field_pool.py --field photonics
"""

import argparse
import collections
import hashlib
import json
import re

from build_domain_specter import reconstruct_abstract
from field_rubrics import NEW_FIELDS
from rescue_pool import CORPUS_CONFIG, CORPUS_DATA, MIN_ABSTRACT_CHARS, gate_failure


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--field", choices=NEW_FIELDS, required=True)
    field = ap.parse_args().field

    gates = json.loads((CORPUS_CONFIG / "sweden_quantum_record_gates.json").read_text(encoding="utf-8"))
    rules = json.loads((CORPUS_CONFIG / f"nordic_{field}_paper_filter.json").read_text(encoding="utf-8"))
    title_terms = re.compile("|".join(f"(?:{p})" for p in rules["paper_level_term_patterns"]), re.IGNORECASE)

    count, sha = collections.Counter(), hashlib.sha256()
    pool_path, title_path = CORPUS_DATA / f"{field}_pool.jsonl", CORPUS_DATA / f"{field}_title_only.jsonl"
    pool_tmp, title_tmp = pool_path.with_suffix(".jsonl.tmp"), title_path.with_suffix(".jsonl.tmp")
    with (open(CORPUS_DATA / f"nordic_{field}_candidate_union.jsonl", encoding="utf-8") as src,
          open(pool_tmp, "w", encoding="utf-8") as pool, open(title_tmp, "w", encoding="utf-8") as title_only):
        for line in src:
            work = json.loads(line)
            count["candidates"] += 1
            failure = gate_failure({"language": (work.get("language") or "").lower(),
                                    "work_type": (work.get("type") or "").lower()}, gates)
            if failure:
                count[f"left out: {failure}"] += 1
                continue
            title = (work.get("display_name") or "").strip()
            abstract = reconstruct_abstract(work.get("abstract_inverted_index"))
            record = json.dumps({"id": work["id"], "display_name": title, "abstract": abstract,
                                 "publication_year": work.get("publication_year")}, ensure_ascii=False) + "\n"
            primary = ((work.get("primary_topic") or {}).get("id") or "").rsplit("/", 1)[-1]
            if title and len(abstract) >= MIN_ABSTRACT_CHARS:
                pool.write(record)
                sha.update(record.encode("utf-8"))
                count["pool"] += 1
            elif primary in work[f"matched_explicit_{field}_topic_ids"] and title_terms.search(title):
                title_only.write(record)
                count["no usable abstract: admitted on topic and title"] += 1
            else:
                count["no usable abstract: left out"] += 1
    pool_tmp.replace(pool_path)
    title_tmp.replace(title_path)
    manifest = {"schema_version": 1, "stage": f"candidate pool ({field})", "min_abstract_chars": MIN_ABSTRACT_CHARS,
                "counts": dict(count), "output": pool_path.name, "output_sha256": sha.hexdigest()}
    (CORPUS_DATA / f"{field}_pool_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
