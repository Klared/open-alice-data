#!/usr/bin/env python3
"""Write shards/manifest.json: the fields, their subfields and paper counts, for the OpenAlice app (docs/METHODOLOGY.md, 3.8).

    python export_shards.py --out manifest.json                                    # definitions only, no corpus needed
    python export_shards.py --out manifest.json --works nordic_fields_works.jsonl  # with counts and field overlap

The file holds definitions and aggregates only: no author, title or work ID. Quantum gets no counts here, because the app's
own files are authoritative for it. `--scores DIR` takes the output of score_subfields.py, checks it against the
config and the corpus, and adds counts per subfield by the provisional policy in subfield_membership.json. A paper can be in
several subfields or in none, so these counts do not add up to the field, whose own counts stay distinct. The scores
themselves are never written to the manifest. Only the standard library is used.

`researchers` is the number of distinct authors with at least one counted paper at a tracked institution. `profiles` counts
the researchers the app would show: at least 4 papers of the field at one tracked institution, each person once, at the
institution with most of them. `--people people_viz.json` counts merged OpenAlex profiles once. Profiles that share an ORCID
and have compatible names also count once (orcid_aliases).
"""

import argparse
import ast
import collections
import datetime
import hashlib
import json
import math
import re
import subprocess
import sys
import unicodedata
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from build_paper_counts import _window_cutoffs, load_institution_index  # noqa: E402
from build_people_data import norm_name, orcid_key  # noqa: E402

CONFIG = HERE.parent / "corpus" / "config" / "subfield_prototypes.json"
MEMBERSHIP = CONFIG.with_name("subfield_membership.json")
QUANTUM_ANCHORS = HERE / "config" / "quantum_area_anchors.json"
UNIVERSITIES = HERE / "universities.json"
MIN_WORKS = 4  # as in build_people_data.py


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_jsonl(path):
    """(line number, row) one at a time: the corpus does not fit in memory."""
    with open(path, encoding="utf-8") as f:
        for number, line in enumerate(f, 1):
            if line.strip():
                yield number, json.loads(line)


def read_field_works(path, fields):
    """The works of any of `fields`. The other lines are skipped unparsed, which is most of the time a pass takes."""
    marks = [json.dumps(f) for f in fields]
    with open(path, encoding="utf-8") as f:
        for line in f:
            if any(mark in line for mark in marks):
                work = json.loads(line)
                if not set(fields).isdisjoint(work.get("fields") or ()):
                    yield work


def git_commit(folder):
    try:
        done = subprocess.run(["git", "-C", str(folder), "rev-parse", "HEAD"], capture_output=True, text=True)
    except OSError:
        return None
    return done.stdout.strip() if done.returncode == 0 else None


def npy_shape(path):
    """The shape in a .npy header, read without numpy."""
    with open(path, "rb") as f:
        if f.read(6) != b"\x93NUMPY":
            raise ValueError(f"{path} is not a .npy file")
        major = f.read(2)[0]
        length = int.from_bytes(f.read(2 if major == 1 else 4), "little")
        return ast.literal_eval(f.read(length).decode("utf-8" if major >= 3 else "latin1"))["shape"]


def load_config(path):
    """The subfield config, its prototype order and the hash of its vectors, after checking them against each other."""
    config = read_json(path)
    order = [s["id"] for field in config["fields"].values() for s in field]
    if len(set(order)) != len(order):
        raise ValueError(f"{path}: subfield ids must be unique")
    vectors = Path(path).parent / config["vectors"]["file"]
    digest = sha256(vectors)
    if digest != config["vectors"]["sha256"]:
        raise ValueError(f"{vectors} does not match the hash in the config")
    shape = npy_shape(vectors)
    if len(shape) != 2 or shape[0] != len(order):
        raise ValueError(f"{vectors}: shape {shape} does not have one row for each of {len(order)} subfields")
    return config, order, digest


def describe(subfield):
    out = {key: subfield[key] for key in ("id", "name", "definition")}
    if subfield.get("children"):
        out["children"] = [describe(child) for child in subfield["children"]]
    return out


def load_aliases(people_path):
    """{merged author id: id of the person it was merged into}."""
    return {alias: p["id"] for p in read_json(people_path)["people"] for alias in p.get("merged_from") or []}


def names_compatible(a, b):
    """Same surname, and given names that are equal or an initial of each other as far as both go."""
    a, b = ([t for t in re.findall(r"\w+", "".join(c for c in unicodedata.normalize("NFKD", norm_name(name))
                                                   if not unicodedata.combining(c)))] for name in (a, b))
    return (len(a) > 1 and len(b) > 1 and a[-1] == b[-1]
            and all(x == y or (min(len(x), len(y)) == 1 and x[0] == y[0]) for x, y in zip(a[:-1], b[:-1])))


def orcid_aliases(works, fields, institutions, aliases, known=()):
    """`aliases` plus the author ids that share an ORCID, and how many were merged or refused.

    Only ids that count_profiles would show in one of `fields` are compared, and a different name is never merged: OpenAlex
    also gives one person's ORCID to a colleague. The id kept is one in `known` (the Quantum people), then the one with most
    papers, then the lowest number.
    """
    tallies = {f: collections.Counter() for f in fields}
    papers, names, orcids = collections.Counter(), {}, {}
    for work in works:
        written_at, authors = set(), set()
        for authorship in work.get("authorships") or []:
            person = authorship.get("author") or {}
            if not person.get("id"):
                continue
            author = aliases.get(person["id"], person["id"])
            authors.add(author)
            names.setdefault(author, collections.Counter())[person.get("display_name") or ""] += 1
            if orcid_key(person.get("orcid")):
                orcids.setdefault(author, collections.Counter())[orcid_key(person["orcid"])] += 1
            written_at.update((author, institutions[i["id"]]) for i in authorship.get("institutions") or []
                              if i.get("id") in institutions)
        papers.update(authors)
        for field in set(work["fields"]) & set(fields):
            tallies[field].update(written_at)

    groups = collections.defaultdict(list)
    for author in set().union(*(find_homes(t) for t in tallies.values())):
        if author in orcids:
            groups[most_common(orcids[author])].append(author)
    merged, report = dict(aliases), {"shared_orcids": 0, "merged": 0, "refused": 0}
    for _, group in sorted(groups.items()):
        if len(group) < 2:
            continue
        report["shared_orcids"] += 1
        kept = []
        for author in sorted(group, key=lambda a: (a not in known, -papers[a], len(a), a)):
            same = next((k for k in kept if names_compatible(most_common(names[k]), most_common(names[author]))), None)
            if same:
                merged[author] = same
                report["merged"] += 1
            else:
                kept.append(author)
        report["refused"] += len(kept) - 1
    return {alias: merged.get(person, person) for alias, person in merged.items()}, report


def most_common(counter):
    """The most frequent key, ties by the key itself, so that the order of the corpus does not matter."""
    return min(counter, key=lambda k: (-counter[k], k))


def load_policy(path, config, order, vectors_sha):
    """The rule that puts papers in subfields, refused unless it was made for these prototypes."""
    policy = read_json(path)
    if policy["prototype_version"] != config["prototype_version"] or policy["vectors_sha256"] != vectors_sha:
        raise ValueError(f"{path} was made for other prototypes; run build_subfield_cutoffs.py")
    if list(policy["subfields"]) != order:
        raise ValueError(f"{path}: its subfields are not those of the config")
    return policy


def load_memberships(scores_dir, policy):
    """{work id: (what happened to it, its subfields)} for every scored file row."""
    out = {}
    for _, row in read_jsonl(Path(scores_dir) / "subfield_scores.jsonl"):
        if row["status"] != "scored" or row["cosine"] is None:  # check_scores refuses a row that contradicts itself
            out[row["id"]] = (row["status"], ())
        elif row["text_basis"] == "title_only":
            out[row["id"]] = ("title_only", ())
        else:
            out[row["id"]] = ("scored", tuple(sid for sid, value in row["cosine"].items()
                                              if sid in policy["subfields"] and value >= policy["subfields"][sid]["cutoff"]))
    return out


def find_homes(tallies):
    """{author: (institution, papers)} for the people the app shows, from {(author, institution): papers}."""
    home = {}
    for (author, label), papers in sorted(tallies.items()):
        if papers >= MIN_WORKS and (author not in home or papers > home[author][1]):
            home[author] = (label, papers)
    return home


def count_profiles(tallies, last_year, country_of, cutoffs, active=None):
    """Researchers by place and window, from {(author, institution): papers} and {(author, institution): last year}.

    With `active`, only those with a paper of a subfield: the last year of one that names them and their institution.

    The rules of extract_authors.py, build_people_data.py and merge_universities.py: MIN_WORKS papers written at one
    institution, and one institution per person, the one with most papers (ties: first by name). As in the app, a person
    belongs to a window when their last paper with that institution on it does, whatever their own affiliation there.
    """
    home = find_homes(tallies)
    out = {"min_works": MIN_WORKS}
    for window, cutoff in cutoffs.items():
        labels = collections.Counter(label for author, (label, _) in home.items()
                                     if (cutoff is None or last_year.get((author, label), 0) >= cutoff)
                                     and (active is None or active.get((author, label), -1) >= (cutoff or 0)))
        countries = collections.Counter()
        for label, n in labels.items():
            if label in country_of:
                countries[country_of[label]] += n
        out[window] = {"total": sum(labels.values()), "by_country": dict(sorted(countries.items())),
                       "by_institution": dict(sorted(labels.items()))}
    return out


def new_buckets(cutoffs):
    return {w: {"total": 0, "by_country": collections.Counter(), "by_institution": collections.Counter()} for w in cutoffs}


def add_work(buckets, windows, countries, places):
    for window in windows:
        buckets[window]["total"] += 1
        buckets[window]["by_country"].update(countries)
        buckets[window]["by_institution"].update(places)


def plain(buckets):
    return {w: {"total": b["total"], "by_country": dict(sorted(b["by_country"].items())),
                "by_institution": dict(sorted(b["by_institution"].items()))} for w, b in buckets.items()}


def count_works(works_path, known_fields, counted_fields, institutions, aliases, current_year, subfields=None, members=None):
    """Counts per field, the overlap between fields, {work id: its fields} and {institution: country}, in one pass.

    A work is attributed as in build_paper_counts.py: once to each tracked institution on it, and once to each country of
    those institutions. The overlap covers every work in the file, with or without a tracked institution.
    With `subfields` ({field: [subfield id]}) and `members` (load_memberships), each subfield is counted the same way.
    """
    cutoffs = _window_cutoffs(current_year)
    works = {f: new_buckets(cutoffs) for f in counted_fields}
    sub_works = {sid: new_buckets(cutoffs) for f in counted_fields for sid in (subfields or {}).get(f, ())}
    sub_last = {sid: {} for sid in sub_works}
    assigned = {f: collections.Counter() for f in counted_fields}
    slots, researchers = collections.Counter(), {f: set() for f in counted_fields}
    combinations, fields_of = collections.Counter(), {}
    tallies = {f: collections.Counter() for f in counted_fields}
    last_year, country_of = {f: {} for f in counted_fields}, {}

    for number, work in read_jsonl(works_path):
        where = f"{works_path}:{number}"
        wid, fields = work.get("id"), work.get("fields")
        if not wid or wid in fields_of:
            raise ValueError(f"{where}: missing or duplicate id {wid!r}")
        if not isinstance(fields, list) or not fields:
            raise ValueError(f"{where}: missing `fields` list")
        unknown = [f for f in fields if f not in known_fields]
        if unknown:
            raise ValueError(f"{where}: unknown field {unknown[0]!r}")
        fields = tuple(sorted(set(fields)))
        fields_of[wid] = fields
        combinations["+".join(fields)] += 1

        places, countries, authors, n_slots, written_at = set(), set(), set(), 0, set()
        for authorship in work.get("authorships") or []:
            tracked = [i for i in authorship.get("institutions") or [] if i.get("id") in institutions]
            if not tracked:
                continue
            n_slots += 1
            places.update(institutions[i["id"]] for i in tracked)
            countries.update(i["country_code"] for i in tracked if i.get("country_code"))
            country_of.update((institutions[i["id"]], i["country_code"]) for i in tracked if i.get("country_code"))
            author = (authorship.get("author") or {}).get("id")
            if author:
                author = aliases.get(author, author)
                authors.add(author)
                written_at.update((author, institutions[i["id"]]) for i in tracked)
        year = work.get("publication_year")
        if not places:
            continue
        everyone = {(authorship.get("author") or {}).get("id") for authorship in work.get("authorships") or []}
        windows = [w for w, cutoff in cutoffs.items() if cutoff is None or (isinstance(year, int) and year >= cutoff)]
        for field in fields:
            if field not in works:
                continue
            slots[field] += n_slots
            researchers[field] |= authors
            tallies[field].update(written_at)
            for author in everyone if isinstance(year, int) else ():
                for label in places:
                    key = (aliases.get(author, author), label)
                    last_year[field][key] = max(year, last_year[field].get(key, 0))
            add_work(works[field], windows, countries, places)
            if members is None:
                continue
            status, all_subfields = members.get(wid, ("not_scored", ()))
            mine = [sid for sid in all_subfields if sid in subfields[field]]
            assigned[field][("none", "one", "several")[min(len(mine), 2)] if status == "scored" else status] += 1
            for sid in mine:
                add_work(sub_works[sid], windows, countries, places)
                for author in everyone:
                    for label in places:
                        key = (aliases.get(author, author), label)
                        sub_last[sid][key] = max(year if isinstance(year, int) else 0, sub_last[sid].get(key, 0))

    counts = {f: {"works": plain(works[f]),
                  "authorships": slots[f], "researchers": len(researchers[f]),
                  "profiles": count_profiles(tallies[f], last_year[f], country_of, cutoffs), "current_year": current_year}
              for f in counted_fields}
    if members is not None:
        for f in counted_fields:
            counts[f]["works_by_subfields"] = {k: assigned[f][k] for k in (
                "none", "one", "several", "title_only", "no_text", "invalid_vector", "not_scored")}
            counts[f]["subfields"] = {sid: {
                "works": plain(sub_works[sid]),
                "profiles": count_profiles(tallies[f], last_year[f], country_of, cutoffs, sub_last[sid])}
                for sid in subfields[f]}
    overlap = {"works_total": len(fields_of), "works_by_field_combination": dict(sorted(combinations.items()))}
    named = set().union(*(c["works"]["all"]["by_institution"] for c in counts.values()))
    return counts, overlap, fields_of, {label: cc for label, cc in sorted(country_of.items()) if label in named}


def check_scores(scores_dir, config, order, config_sha, vectors_sha, fields_of):
    """Fail unless the scores belong to this config and corpus. Returns the coverage per field."""
    manifest = read_json(Path(scores_dir) / "subfield_scores_manifest.json")
    prototypes = manifest.get("prototypes")
    for name, found, expected in (
            ("prototype order", manifest.get("prototype_order"), order),
            ("prototype version", manifest.get("prototype_version"), config["prototype_version"]),
            ("config sha256", (manifest.get("config") or {}).get("sha256"), config_sha),
            ("prototypes sha256", prototypes.get("sha256") if isinstance(prototypes, dict) else None, vectors_sha)):
        if found != expected:
            raise ValueError(f"{scores_dir}: the {name} of the scores does not match the config")

    path = Path(scores_dir) / "subfield_scores.jsonl"
    seen, scored = set(), collections.Counter()
    for number, row in read_jsonl(path):
        where, wid = f"{path}:{number}", row.get("id")
        if wid in seen:
            raise ValueError(f"{where}: duplicate id {wid!r}")
        if wid not in fields_of:
            raise ValueError(f"{where}: {wid!r} is not in the corpus")
        seen.add(wid)
        if set(row["fields"]) != set(fields_of[wid]):
            raise ValueError(f"{where}: the fields differ from those in the corpus")
        cosine, fields = row["cosine"], [f for f in fields_of[wid] if f in config["fields"]]
        if (cosine is not None) != (row["status"] == "scored"):
            raise ValueError(f"{where}: status {row['status']!r} does not fit the scores")
        if cosine is None:
            continue
        if not fields or set(cosine) != {s["id"] for f in fields for s in config["fields"][f]}:
            raise ValueError(f"{where}: the scores are not those of the subfields of {fields}")
        if not all(type(v) in (int, float) and math.isfinite(v) and -1 <= v <= 1 for v in cosine.values()):
            raise ValueError(f"{where}: a score is not a number between -1 and 1")
        scored.update(fields)
    total = collections.Counter(f for fields in fields_of.values() for f in fields)
    return {f: {"works": total[f], "scored": scored[f]} for f in config["fields"]}


def build_manifest(config_path=CONFIG, works=None, scores=None, people=None, current_year=None, membership=MEMBERSHIP):
    """The manifest, and the coverage of the scores when they were given."""
    config, order, vectors_sha = load_config(config_path)
    config_sha = sha256(config_path)
    new_fields = list(config["fields"])
    counts, overlap, coverage, institutions, policy, members = {}, None, None, None, None, None
    if works:
        current_year = current_year or datetime.datetime.now(datetime.timezone.utc).year
        if scores:
            policy = load_policy(membership, config, order, vectors_sha)
            members = load_memberships(scores, policy)
        places = load_institution_index(read_json(UNIVERSITIES))
        known = {p["id"] for p in read_json(people)["people"]} if people else ()
        aliases, _ = orcid_aliases(read_field_works(works, new_fields), new_fields, places,
                                   load_aliases(people) if people else {}, known)
        counts, overlap, fields_of, institutions = count_works(
            works, {"quantum", *new_fields}, new_fields, places, aliases, current_year,
            {f: [s["id"] for s in config["fields"][f]] for f in new_fields}, members)
        if scores:
            coverage = check_scores(scores, config, order, config_sha, vectors_sha, fields_of)
            policy = {**{k: policy[k] for k in ("policy", "version", "provisional", "rule", "prototype_version", "subfields")},
                      "scores_sha256": sha256(Path(scores) / "subfield_scores.jsonl")}

    quantum = [{"id": a["domain_key"], "name": a["name"]} for a in read_json(QUANTUM_ANCHORS)["areas"]]
    return {
        "schema_version": 1,
        "source": {"repo": "Klared/open-alice-data", "commit": git_commit(Path(config_path).resolve().parent)},
        "prototypes": {
            "version": config["prototype_version"],
            "config_sha256": config_sha,
            "vectors_sha256": vectors_sha,
            "encoder": {key: config["encoder"][key] for key in ("model", "revision")},
            "order": order,
        },
        "fields": [
            {"id": "quantum", "status": "available", "subfield_basis": "existing_shares", "subfields": quantum, "counts": None},
            *({"id": f, "status": "counts_only" if works else "unavailable", "subfield_basis": "cosine_similarity",
               "subfields": [describe(s) for s in config["fields"][f]], "counts": counts.get(f)} for f in new_fields),
        ],
        "membership": policy,
        "institutions": institutions,
        "overlap": overlap,
    }, coverage


def write_manifest(path, manifest):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--config", type=Path, default=CONFIG)
    ap.add_argument("--works", type=Path, help="nordic_fields_works.jsonl; without it, definitions only")
    ap.add_argument("--scores", type=Path, help="output folder of score_subfields.py: adds counts per subfield, never the scores")
    ap.add_argument("--people", type=Path, help="people_viz.json, to count merged authors once")
    args = ap.parse_args()
    if not args.works and (args.scores or args.people):
        ap.error("--scores and --people need --works")
    manifest, coverage = build_manifest(args.config, args.works, args.scores, args.people)
    write_manifest(args.out, manifest)
    print(f"Wrote {args.out}: " + ", ".join(f"{f['id']} {f['status']}" for f in manifest["fields"]))
    for field, c in (coverage or {}).items():
        print(f"{field}: {c['scored']} of {c['works']} works scored")


if __name__ == "__main__":
    main()
