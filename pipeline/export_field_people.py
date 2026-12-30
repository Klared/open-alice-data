#!/usr/bin/env python3
"""Write the researchers of photonics and nanofabrication for the OpenAlice app (docs/METHODOLOGY.md, 3.9).

    python export_field_people.py --works nordic_fields_works.jsonl --scores DIR --people people_viz.json \\
        --manifest shards/manifest.json --topics openalex_topics_snapshot.jsonl --out APP/public/data/fields

For each field: people.json, taxonomy.json, collaborations.json and person_papers/NN.json, in the shape of src/types/fieldPeople.ts of the
app. The files hold names, so they must stay out of git. Who counts, where and when is decided as in export_shards.py, and
the export fails unless its people add up to every `profiles` total of the manifest. null means "not known", never zero.
Only the standard library is used, and the corpus is read as a stream.
"""

import argparse
import collections
import dataclasses
import datetime
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import export_shards as shards  # noqa: E402
from build_collaborations import TOP_N  # noqa: E402
from build_taxonomy_data import (  # noqa: E402
    build_tax_levels, build_tree, extract_topic_entries, greedy_path, prune_paths)
from build_paper_counts import _window_cutoffs, load_institution_index  # noqa: E402
from build_people_data import (  # noqa: E402
    APPLIED_TERMS, DEFAULT_CONFIDENCE_K, THEORY_TERMS, _word_re, builder_thinker_heuristic, h_index, quantum_share_score,
    reconstruct_abstract)
from person_shards import N_SHARDS, num, shard_of  # noqa: E402

TOP_TOPICS = 3  # as in extract_authors.py
OPTIONAL = ("orcid", "country", "topic", "total_papers", "field_share", "x", "y", "global_h_index", "first_year", "last_year",
            "current_institution")


@dataclasses.dataclass(slots=True)
class Paper:
    id: str
    fields: tuple
    year: int | None
    citations: int
    n_authors: int
    title: str
    doi: str
    terms: str  # the Builder and Thinker words of the title and abstract, all that the y axis needs
    topic: str | None
    topics: tuple
    disciplines: tuple  # (OpenAlex field, subfield, topic, weight) of each topic
    authorships: list  # (author id or None, name, ORCID, tracked universities, {institution name: university or None})


def file_sha256(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def lexicon_terms(work):
    text = f"{work.get('display_name') or ''}. {reconstruct_abstract(work.get('abstract_inverted_index'))}".lower()
    return " ".join(t for t in _word_re.findall(text) if t in APPLIED_TERMS or t in THEORY_TERMS)


def load_topics(path):
    """{topic id: its name, subfield and field} from the snapshot of 01_snapshot_openalex_topics.py."""
    return {t["id"]: {k: {"display_name": t[k]["display_name"]} if k != "display_name" else t[k]
                      for k in ("display_name", "subfield", "field")} for _, t in shards.read_jsonl(path)}


def disciplines_of(work, topics):
    """The topics of a paper with their weights, as in the Quantum tree, each under the parents the snapshot gives it.

    Papers downloaded at different times can put one topic under different parents. A topic the snapshot lacks keeps its own.
    """
    def placed(topic):
        return {**topic, **topics.get(topic.get("id"), {})}
    primary = work.get("primary_topic")
    return tuple(extract_topic_entries({"topics": [placed(t) for t in work.get("topics") or []],
                                        "primary_topic": placed(primary) if primary else None}))


def topic_coverage(works_path, field, topics):
    """What the papers of a field say about their topics, and how much the snapshot changed."""
    count, seen = collections.Counter(), set()
    for work in shards.read_field_works(works_path, [field]):
        own = work.get("topics") or ([work["primary_topic"]] if work.get("primary_topic") else [])
        count["papers"] += 1
        count["papers_with_primary_topic"] += bool(work.get("primary_topic"))
        count["papers_without_topics"] += not disciplines_of(work, topics)
        for topic in own:
            seen.add(topic.get("id"))
            count["topic_entries"] += 1
            known = topics.get(topic.get("id"))
            count["entries_not_in_snapshot"] += known is None
            count["entries_moved_by_snapshot"] += known is not None and any(
                (topic.get(k) or {}).get("display_name") != known[k]["display_name"] for k in ("subfield", "field"))
    keys = ("papers", "papers_with_primary_topic", "papers_without_topics", "topic_entries", "entries_not_in_snapshot",
            "entries_moved_by_snapshot")
    return {**{k: count[k] for k in keys}, "distinct_topics": len(seen)}


def build_taxonomy(name, papers_of, members, cutoffs):
    """The tree of OpenAlex fields, subfields and topics, and everyone's one path in it, by the rules of the Quantum tree."""
    weights, raw = {}, {}
    for person, papers in papers_of.items():
        macro_w, meso_w, micro_w = weights[person] = [collections.defaultdict(float) for _ in range(3)]
        for macro, meso, micro, w in (entry for paper in papers for entry in paper.disciplines):
            macro_w[macro] += w
            if meso:
                meso_w[macro, meso] += w
                if micro:
                    micro_w[macro, meso, micro] += w
        raw[person] = greedy_path(macro_w, meso_w, micro_w)
    paths = prune_paths(raw)
    return build_tree(name, paths), {person: {
        "tax_path": paths[person], "tax_levels": build_tax_levels(paths[person], *weights[person]),
        "tax_evidence": sum(bool(p.disciplines) for p in papers_of[person]),
        "in_subfields": {w: sum(bool(members[p.id]) and in_window(p.year, c) for p in papers_of[person])
                         for w, c in cutoffs.items()},
    } for person in papers_of}


def load_papers(works_path, fields, institutions, topics):
    """The papers of `fields`, without their abstracts, which would not fit."""
    papers = []
    for work in shards.read_field_works(works_path, fields):
        authorships = []
        for authorship in work.get("authorships") or []:
            author, places = authorship.get("author") or {}, authorship.get("institutions") or []
            authorships.append((
                author.get("id"), author.get("display_name") or "", author.get("orcid"),
                tuple({institutions[i["id"]] for i in places if i.get("id") in institutions}),
                {sys.intern(i["display_name"]): institutions.get(i.get("id")) for i in places if i.get("display_name")}))
        year = work.get("publication_year")
        papers.append(Paper(
            work["id"], tuple(work["fields"]), year if isinstance(year, int) else None, work.get("cited_by_count") or 0,
            len(authorships), (work.get("display_name") or "").strip(), (work.get("doi") or "").replace("https://doi.org/", ""),
            lexicon_terms(work), (work.get("primary_topic") or {}).get("display_name"),
            tuple(t["display_name"] for t in work.get("topics") or [] if t.get("display_name")),
            disciplines_of(work, topics), authorships))
    return papers


def load_cosines(scores_dir):
    """{work id: {subfield: cosine}} for the scored papers with an abstract, and the ids of all papers with one."""
    cosines, with_abstract = {}, set()
    for _, row in shards.read_jsonl(Path(scores_dir) / "subfield_scores.jsonl"):
        if row["text_basis"] == "title_abstract":
            with_abstract.add(row["id"])
            if row["status"] == "scored" and row["cosine"] is not None:
                cosines[row["id"]] = row["cosine"]
    return cosines, with_abstract


def ranked(counter, n):
    """The n most frequent keys, ties by key."""
    return sorted(counter, key=lambda k: (-counter[k], k))[:n]


def in_window(year, cutoff):
    return cutoff is None or (year is not None and year >= cutoff)


def mix_of(papers, members, order, cutoff):
    """Each paper with a subfield weighs 1, split evenly over its subfields. None when there is no such paper."""
    weights = dict.fromkeys(order, 0.0)
    for paper in papers:
        mine = members[paper.id] if in_window(paper.year, cutoff) else ()
        for sid in mine:
            weights[sid] += 1 / len(mine)
    total = sum(weights.values())
    if not total:
        return None
    mix = [round(w / total, 6) for w in weights.values()]
    top = mix.index(max(mix))
    mix[top] = round(1 - sum(mix[:top] + mix[top + 1:]), 6)  # the rounding error goes where it matters least
    return mix


def builder_thinker(papers):
    """The heuristic of the Quantum people over titles and abstracts, or None when they hold none of its words."""
    texts = [p.terms for p in papers if p.terms]
    if not texts:
        return None
    # Without topics and keywords: "photonics" and "devices" in the names of the topics would make everybody a Builder.
    return builder_thinker_heuristic({"_abstracts": texts, "top_topics": [], "top_keywords": [], "example_titles": []})


def quantum_facts(record, field_papers, field_h_index):
    """What the OpenAlex profile in the Quantum data says about the whole career; a total below its own part is not one."""
    total, h = record.get("openalex_works_count"), record.get("global_h_index")
    total = total if total and total >= field_papers else None
    return total, h if h is not None and h >= field_h_index else None, record.get("current_institution")


def build_field(field, papers, order, members, cosines, aliases, quantum, country_of, cutoffs):
    """The people of a field and {person: their papers}."""
    papers = [p for p in papers if field in p.fields]
    members = {p.id: [sid for sid in members.get(p.id, ("", ()))[1] if sid in order] for p in papers}
    tallies, last, sub_last = collections.Counter(), {}, {sid: {} for sid in order}
    papers_of, names, orcids = collections.defaultdict(list), {}, {}
    institutions_of, merged_from = collections.defaultdict(collections.Counter), collections.defaultdict(set)
    for paper in papers:
        authors, written_at = set(), set()
        places = {label for *_, labels, _ in paper.authorships for label in labels}
        for raw, name, orcid, labels, own in paper.authorships:
            if not raw:
                continue
            author = aliases.get(raw, raw)
            authors.add(author)
            written_at.update((author, label) for label in labels)
            if raw != author:
                merged_from[author].add(raw)
            names.setdefault(author, {}).setdefault(raw == author, collections.Counter())[name] += 1
            if orcid:
                orcids.setdefault(author, {}).setdefault(raw == author, collections.Counter())[orcid] += 1
            institutions_of[author].update((label, name) for name, label in own.items() if label)
        tallies.update(written_at)
        for author in authors:
            papers_of[author].append(paper)
            for label in places if paper.year is not None else ():
                for years in (last, *(sub_last[sid] for sid in members[paper.id])):
                    years[author, label] = max(paper.year, years.get((author, label), 0))

    people = []
    for author, (home, _) in shards.find_homes(tallies).items():
        mine, record = papers_of[author], quantum.get(author)
        n, h = len(mine), h_index([p.citations for p in mine])
        confidence = n / (n + DEFAULT_CONFIDENCE_K)
        total, global_h, current = quantum_facts(record, n, h) if record else (None, None, None)
        x_raw, share = quantum_share_score(n, total) if total else (None, None)
        y_raw = builder_thinker(mine)
        topics = ranked(collections.Counter(t for p in mine for t in p.topics), TOP_TOPICS)
        yearly = {}
        for paper in mine:
            if paper.year is not None:
                year = yearly.setdefault(paper.year, {"papers": 0, "citations": 0})
                year["papers"] += 1
                year["citations"] += paper.citations
        subfields = {}
        for sid in order:
            inside = [p for p in mine if sid in members[p.id]]
            scores = [cosines[p.id][sid] for p in mine if p.id in cosines]
            subfields[sid] = {"papers": {w: sum(in_window(p.year, c) for p in inside) for w, c in cutoffs.items()},
                              "last_year": sub_last[sid].get((author, home)),
                              "affinity": round(sum(scores) / len(scores), 4) if scores else None}
        own_names, own_orcids = names[author], orcids.get(author, {})
        people.append({
            "id": author,
            "name": record["name"] if record else shards.most_common(own_names.get(True) or own_names[False]),
            "orcid": (record or {}).get("orcid") or
                     (shards.most_common(own_orcids.get(True) or own_orcids[False]) if own_orcids else None),
            "university": home,
            "institution": shards.most_common(collections.Counter(
                {name: k for (label, name), k in institutions_of[author].items() if label == home}) or {home: 1}),
            "country": country_of.get(home),
            "topic": next(iter(ranked(collections.Counter(p.topic for p in mine if p.topic), 1)), None),
            "topics": topics,
            "field_papers": n,
            "total_papers": total,
            "field_share": round(share, 4) if total else None,
            "x": round(x_raw * confidence, 4) if total else None,
            "y": round(y_raw * confidence, 4) if y_raw is not None else None,
            "x_raw": round(x_raw, 4) if total else None,
            "y_raw": round(y_raw, 4) if y_raw is not None else None,
            "confidence": round(confidence, 3),
            "field_h_index": h,
            "global_h_index": global_h,
            "first_year": min(yearly, default=None),
            "last_year": last.get((author, home)),
            "yearly": {str(y): v for y, v in sorted(yearly.items())},
            "subfields": subfields,
            "mix": {w: mix_of(mine, members, order, cutoff) for w, cutoff in cutoffs.items()},
            "merged_from": sorted(merged_from[author] | set((record or {}).get("merged_from") or [])),
            "in_quantum": record is not None,
            "current_institution": current,
        })
    people.sort(key=lambda p: (-p["field_papers"], p["id"]))
    return people, {p["id"]: papers_of[p["id"]] for p in people}, members


def profile_totals(people, cutoffs, sid=None):
    """What `profiles` of the manifest must say, from the exported records alone."""
    out = {"min_works": shards.MIN_WORKS}
    for window, cutoff in cutoffs.items():
        here = [p for p in people if in_window(p["last_year"], cutoff)
                and (sid is None or (p["subfields"][sid]["last_year"] is not None
                                     and in_window(p["subfields"][sid]["last_year"], cutoff)))]
        out[window] = {"total": len(here),
                       "by_country": dict(sorted(collections.Counter(p["country"] for p in here if p["country"]).items())),
                       "by_institution": dict(sorted(collections.Counter(p["university"] for p in here).items()))}
    return out


def flatten(value, path=()):
    if not isinstance(value, dict):
        return {path: value}
    return {k: v for key, inner in value.items() for k, v in flatten(inner, (*path, key)).items()}


def verify_totals(field, people, order, counts, cutoffs):
    """Fail unless the people add up to every cell of the manifest. Returns the number of cells compared."""
    found = {"field": profile_totals(people, cutoffs), **{sid: profile_totals(people, cutoffs, sid) for sid in order}}
    expected = {"field": counts["profiles"], **{sid: counts["subfields"][sid]["profiles"] for sid in order}}
    found, expected = flatten(found), flatten(expected)
    wrong = [f"{' / '.join(k)}: {found.get(k)} here, {expected.get(k)} in the manifest"
             for k in sorted(found.keys() | expected.keys()) if found.get(k) != expected.get(k)]
    if wrong:
        raise ValueError(f"{field}: {len(wrong)} totals differ from the manifest, first: " + "; ".join(wrong[:5]))
    return len(expected)


def build_collaborations(people, papers_of, aliases):
    """Top co-authors among the people of the field and top other institutions, by shared papers (build_collaborations.py).

    Unlike there, a paper counts once per institution however many co-authors it has from it, and once per person.
    """
    name_of = {p["id"]: p["name"] for p in people}
    out = {}
    for person in people:
        me = person["id"]
        coauthors, institutions = collections.Counter(), collections.Counter()
        for paper in papers_of[me]:
            others, mine, theirs = set(), set(), set()
            for raw, _, _, _, own in paper.authorships:
                author = aliases.get(raw, raw)
                if not author:
                    continue
                if author == me:
                    mine.update(own)
                else:
                    theirs.update(own)
                    if author in name_of:
                        others.add(author)
            coauthors.update(others)
            institutions.update(theirs - mine)
        entry = {}
        if coauthors:
            entry["top_coauthors"] = [{"id": a, "name": name_of[a], "papers": coauthors[a]} for a in ranked(coauthors, TOP_N)]
        if institutions:
            entry["top_institutions"] = [{"name": i, "papers": institutions[i]} for i in ranked(institutions, TOP_N)]
        if entry:
            out[me] = entry
    return dict(sorted(out.items()))


def load_positions(folder, field):
    """{work id: (ux, uy)} from build_field_umap.py, scaled as for the Quantum papers. Empty without a folder."""
    if folder is None:
        return {}
    from build_person_papers import load_umap_scaled  # needs numpy

    return load_umap_scaled(Path(folder) / f"work_umap_{field}.npz")


def build_paper_shards(papers_of, members, order, with_abstract, positions):
    out = [{} for _ in range(N_SHARDS)]
    for person, papers in sorted(papers_of.items()):
        out[shard_of(person)][person] = sorted((
            [num(p.id), p.year or 0, p.citations, p.n_authors, [i for i, sid in enumerate(order) if sid in members[p.id]],
             p.title, p.doi, p.id in with_abstract, *positions.get(p.id, (-1, -1))] for p in papers), key=lambda row: (row[1], row[0]))
    return out


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    tmp.replace(path)


def export(works, scores, people_path, manifest_path, topics_path, out, positions_dir=None, config_path=shards.CONFIG, membership=shards.MEMBERSHIP):
    """Write the files of every field and return a report without names."""
    config, order, vectors_sha = shards.load_config(config_path)
    policy = shards.load_policy(membership, config, order, vectors_sha)
    manifest = shards.read_json(manifest_path)
    scores_sha, works_sha = file_sha256(Path(scores) / "subfield_scores.jsonl"), file_sha256(works)
    if (manifest.get("membership") or {}).get("scores_sha256") != scores_sha:
        raise ValueError(f"{manifest_path} was made from other scores; run export_shards.py again")
    if shards.read_json(Path(scores) / "subfield_scores_manifest.json")["input"]["sha256"] != works_sha:
        raise ValueError(f"{scores} was made from another corpus")
    quantum = {p["id"]: p for p in shards.read_json(people_path)["people"]}
    fields, institutions = list(config["fields"]), load_institution_index(shards.read_json(shards.UNIVERSITIES))
    aliases, merges = shards.orcid_aliases(shards.read_field_works(works, fields), fields, institutions,
                                           shards.load_aliases(people_path), quantum)
    topics, topics_sha = load_topics(topics_path), file_sha256(topics_path)
    papers = load_papers(works, fields, institutions, topics)
    members = shards.load_memberships(scores, policy)
    cosines, with_abstract = load_cosines(scores)

    built, report = {}, {"orcid": merges, "fields": {}}
    for field in fields:
        sids = [s["id"] for s in config["fields"][field]]
        counts = next(f["counts"] for f in manifest["fields"] if f["id"] == field)
        cutoffs = _window_cutoffs(counts["current_year"])
        people, papers_of, mine = build_field(field, papers, sids, members, cosines, aliases, quantum,
                                              manifest["institutions"], cutoffs)
        cells = verify_totals(field, people, sids, counts, cutoffs)
        coverage = {key: sum(p[key] is not None for p in people) for key in OPTIONAL}
        coverage.update({f"mix.{w}": sum(p["mix"][w] is not None for p in people) for w in cutoffs})
        coverage.update({f"affinity.{sid}": sum(p["subfields"][sid]["affinity"] is not None for p in people) for sid in sids})
        head = {"schema_version": 1, "field": field,
                "generated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
                "source": {"repo": "Klared/open-alice-data", "commit": shards.git_commit(HERE)},
                "works_sha256": works_sha, "scores_sha256": scores_sha}
        positions = load_positions(positions_dir, field)
        shown = {p.id for papers_ in papers_of.values() for p in papers_}
        tree, places = build_taxonomy(field, papers_of, mine, cutoffs)
        lengths = collections.Counter(len(p["tax_path"]) for p in places.values())
        found = topic_coverage(works, field, topics)
        found["people_by_levels"] = {str(n): lengths[n] for n in range(4)}
        built[field] = ({
            **head,
            "membership": {k: policy[k] for k in ("policy", "version", "provisional", "prototype_version")},
            "current_year": counts["current_year"], "min_works": shards.MIN_WORKS, "subfield_order": sids,
            "coverage": coverage, "people": people,
        }, build_collaborations(people, papers_of, aliases), build_paper_shards(papers_of, mine, sids, with_abstract, positions),
            {**head, "topics_sha256": topics_sha, "coverage": found, "taxonomy": tree, "people": places})
        report["fields"][field] = {"people": len(people), "in_quantum": sum(p["in_quantum"] for p in people),
                                   "manifest_cells_checked": cells, "coverage": coverage, "topics": found,
                                   "papers": len(shown), "papers_with_position": len(shown & positions.keys())}
    # Nothing is written until every field agrees with the manifest.
    for field, (people, collaborations, paper_shards, taxonomy) in built.items():
        folder = Path(out) / field
        for i, shard in enumerate(paper_shards):
            write_json(folder / "person_papers" / f"{i:02d}.json", shard)
        write_json(folder / "collaborations.json", collaborations)
        write_json(folder / "taxonomy.json", taxonomy)
        write_json(folder / "people.json", people)
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--works", type=Path, required=True, help="nordic_fields_works.jsonl")
    ap.add_argument("--scores", type=Path, required=True, help="output folder of score_subfields.py")
    ap.add_argument("--people", type=Path, required=True, help="people_viz.json: merged authors and facts on whole careers")
    ap.add_argument("--manifest", type=Path, required=True, help="manifest.json of export_shards.py, made from the same files")
    ap.add_argument("--topics", type=Path, required=True, help="openalex_topics_snapshot.jsonl: where each topic belongs")
    ap.add_argument("--out", type=Path, required=True, help="folder that gets one folder per field")
    ap.add_argument("--positions", type=Path, help="output folder of build_field_umap.py; without it no paper has a position")
    args = ap.parse_args()
    print(json.dumps(export(args.works, args.scores, args.people, args.manifest, args.topics, args.out, args.positions), indent=2))


if __name__ == "__main__":
    main()
