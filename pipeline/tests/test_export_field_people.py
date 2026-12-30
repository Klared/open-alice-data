"""Tests with small synthetic works and invented names: no corpus, no model and no network.

    python -m unittest discover -s pipeline/tests
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import export_field_people as people_export  # noqa: E402
import export_shards as shards  # noqa: E402
from build_people_data import builder_thinker_heuristic, reconstruct_abstract  # noqa: E402

A, B = list(shards.read_json(shards.UNIVERSITIES).values())[:2]
AT_A = {"id": A["openalex_institution_id"], "country_code": "SE", "display_name": "Institute A"}
AT_B = {"id": B["openalex_institution_id"], "country_code": "DK", "display_name": "Institute B"}
ELSEWHERE = {"id": "https://openalex.org/I0", "country_code": "US", "display_name": "Far Away"}
COMM, IMAGING, SENSING, PROCESSING = SIDS = [
    f"photonics.{s}" for s in ("communication", "imaging", "sensing_metrology", "materials_processing")]
NANO = [f"nanofabrication.{s}" for s in (
    "deposition_growth", "patterning_transfer", "characterization_metrology", "integration_packaging")]
YEAR = 2026
IN, OUT = 0.9, 0.1  # above and below every cutoff


def author_id(number):
    return f"https://openalex.org/A{number}"


def topic(name, subfield, field, score=0.9):
    return {"id": f"https://openalex.org/T{name}", "display_name": name, "score": score,
            "subfield": {"display_name": subfield}, "field": {"display_name": field}}


LASERS = topic("Lasers", "Optics", "Physics")
FIBRES = topic("Fibres", "Optics", "Physics")
CELLS = topic("Cells", "Biology", "Life")


def slot(number, *places, name=None, orcid=None):
    return {"author": {"id": author_id(number), "display_name": name or f"Test Person{number}",
                       "orcid": orcid and f"https://orcid.org/{orcid}"}, "institutions": list(places)}


class ExportFieldPeople(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.works, self.scores = [], []
        self.snapshot = [LASERS, FIBRES, CELLS]

    def paper(self, *authorships, subfields=(), fields=("photonics",), year=YEAR, words="plain words", title="A title", cites=0, topics=None):
        number = len(self.works) + 1
        wid = f"https://openalex.org/W{number}"
        self.works.append({
            "id": wid, "fields": list(fields), "publication_year": year, "cited_by_count": cites, "display_name": title,
            "doi": f"https://doi.org/10.0/{number}", "authorships": list(authorships),
            "abstract_inverted_index": {w: [i] for i, w in enumerate(words.split())} if words else None,
            "primary_topic": {"display_name": "Topic one"}, "topics": [{"display_name": "Topic one"}, {"display_name": "Topic two"}]})
        if topics is not None:
            self.works[-1].update(topics=topics, primary_topic=topics[0] if topics else None)
        cosine = {sid: IN if sid in subfields else OUT for f, sids in (("photonics", SIDS), ("nanofabrication", NANO))
                  if f in fields for sid in sids}
        self.scores.append({"id": wid, "text_basis": "title_abstract" if words else "title_only", "fields": list(fields),
                            "status": "scored" if cosine else "no_scorable_field", "cosine": cosine or None})
        return number

    def papers(self, n, *authorships, **kwargs):
        for _ in range(n):
            self.paper(*authorships, **kwargs)

    def write(self, name, value, lines=False):
        path = self.dir / name
        path.write_text("".join(json.dumps(v) + "\n" for v in value) if lines else json.dumps(value), encoding="utf-8")
        return path

    def prepare(self, quantum=()):
        config, order, vectors_sha = shards.load_config(shards.CONFIG)
        self.works_path = self.write("works.jsonl", self.works, lines=True)
        self.write("subfield_scores.jsonl", self.scores, lines=True)
        self.write("subfield_scores_manifest.json", {
            "prototype_order": order, "prototype_version": config["prototype_version"],
            "config": {"sha256": shards.sha256(shards.CONFIG)}, "prototypes": {"sha256": vectors_sha},
            "input": {"sha256": shards.sha256(self.works_path)}})
        self.people_path = self.write("people_viz.json", {"people": list(quantum)})
        manifest, _ = shards.build_manifest(works=self.works_path, scores=self.dir, people=self.people_path, current_year=YEAR)
        self.manifest_path = self.write("manifest.json", manifest)
        self.topics_path = self.write("topics.jsonl", self.snapshot, lines=True)

    def export(self, quantum=(), field="photonics"):
        self.prepare(quantum)
        self.report = people_export.export(self.works_path, self.dir, self.people_path, self.manifest_path, self.topics_path, self.dir / "out")
        folder = self.dir / "out" / field
        self.collaborations = shards.read_json(folder / "collaborations.json")
        self.rows = {k: v for path in (folder / "person_papers").iterdir() for k, v in shards.read_json(path).items()}
        self.file = shards.read_json(folder / "people.json")
        self.taxonomy = shards.read_json(folder / "taxonomy.json")
        return {int(p["id"].rsplit("/A", 1)[1]): p for p in self.file["people"]}

    def test_four_papers_at_one_institution_make_a_person_and_ties_go_to_the_first_name(self):
        self.papers(3, slot(1, AT_A))
        self.papers(3, slot(2, AT_A))
        self.papers(3, slot(2, AT_B))
        self.papers(4, slot(3, AT_A))
        self.papers(4, slot(3, AT_B))
        self.papers(4, slot(4, AT_A))
        self.papers(5, slot(4, AT_B))
        self.papers(1, slot(4, ELSEWHERE))
        people = self.export()
        self.assertEqual(sorted(people), [3, 4])
        self.assertEqual(people[3]["university"], min(A["label"], B["label"]))
        self.assertEqual((people[4]["university"], people[4]["institution"], people[4]["country"], people[4]["field_papers"]),
                         (B["label"], "Institute B", "DK", 10))

    def test_a_period_needs_a_paper_that_names_the_person_and_their_home(self):
        self.papers(4, slot(1, AT_A), year=2015, subfields=[COMM])
        self.paper(slot(1, AT_B), year=2026, subfields=[COMM])  # their home is not on this one
        self.paper(slot(1, AT_B), slot(2, AT_A), year=2018, subfields=[IMAGING])  # it is here, through a colleague
        person = self.export()[1]
        self.assertEqual(person["last_year"], 2018)
        self.assertEqual({s: v["last_year"] for s, v in person["subfields"].items()},
                         {COMM: 2015, IMAGING: 2018, SENSING: None, PROCESSING: None})
        self.assertEqual(person["subfields"][COMM]["papers"], {"all": 5, "last5": 1, "last10": 1})
        profiles = next(f for f in shards.read_json(self.manifest_path)["fields"] if f["id"] == "photonics")["counts"]["profiles"]
        self.assertEqual([profiles[w]["total"] for w in ("all", "last10", "last5")], [1, 1, 0])

    def test_a_paper_with_several_subfields_is_split_evenly_in_the_mix(self):
        self.papers(1, slot(1, AT_A), subfields=[COMM])
        self.papers(1, slot(1, AT_A), subfields=[COMM, IMAGING, SENSING], year=2019)
        self.papers(2, slot(1, AT_A), year=2010)
        self.papers(4, slot(2, AT_A))
        people = self.export()
        self.assertEqual(self.file["subfield_order"], SIDS)
        for got, want in zip(people[1]["mix"]["all"], (2 / 3, 1 / 6, 1 / 6, 0)):
            self.assertAlmostEqual(got, want, places=5)
        self.assertAlmostEqual(sum(people[1]["mix"]["all"]), 1, places=12)
        self.assertEqual(people[1]["mix"]["last5"], [1, 0, 0, 0])
        self.assertEqual(people[2]["mix"], {"all": None, "last5": None, "last10": None})
        self.assertEqual([row[4] for row in self.rows[author_id(1)]], [[], [], [0, 1, 2], [0]])

    def test_title_only_papers_count_but_have_no_subfield_or_affinity(self):
        self.papers(4, slot(1, AT_A), subfields=[COMM], words=None)
        self.papers(3, slot(2, AT_A), subfields=[COMM], words=None)
        self.papers(1, slot(2, AT_A))
        people = self.export()
        self.assertEqual(people[1]["field_papers"], 4)
        self.assertEqual(people[1]["subfields"][COMM], {"papers": {"all": 0, "last5": 0, "last10": 0}, "last_year": None,
                                                       "affinity": None})
        self.assertIsNone(people[1]["mix"]["all"])
        self.assertEqual({row[7] for row in self.rows[author_id(1)]}, {False})
        self.assertEqual(people[2]["subfields"][COMM]["affinity"], OUT)

    def test_an_id_repeated_on_a_work_counts_once(self):
        self.papers(3, slot(1, AT_A), slot(1, AT_A))
        self.assertEqual(self.export(), {})
        self.paper(slot(1, AT_A), slot(2, AT_A))
        person = self.export()[1]
        self.assertEqual((person["field_papers"], person["yearly"]), (4, {"2026": {"papers": 4, "citations": 0}}))

    def test_a_shared_orcid_merges_only_compatible_names(self):
        self.papers(5, slot(10, AT_A, name="Ida Testberg", orcid="1"))
        self.papers(4, slot(11, AT_A, name="I. Testberg", orcid="1"))
        self.paper(slot(10, AT_A, name="Ida Testberg", orcid="1"), slot(11, AT_A, name="I. Testberg", orcid="1"))
        self.papers(4, slot(12, AT_A, name="Olof Falskman", orcid="1"))
        self.papers(3, slot(13, AT_A, name="Ida Testberg", orcid="1"))  # too few papers to be a person of its own
        people = self.export()
        self.assertEqual(sorted(people), [10, 12])
        self.assertEqual((people[10]["field_papers"], people[10]["merged_from"]), (10, [author_id(11)]))
        self.assertEqual(self.report["orcid"], {"shared_orcids": 1, "merged": 1, "refused": 1})
        self.assertNotIn(author_id(10), self.collaborations)  # not their own co-author

    def test_the_id_kept_is_in_quantum_then_has_most_papers_then_is_lowest(self):
        def kept(known, *sizes):
            works = [{"fields": ["photonics"], "authorships": [slot(n, AT_A, name="Ida Testberg", orcid="1")]}
                     for n, size in sizes for _ in range(size)]
            aliases, _ = shards.orcid_aliases(works, ["photonics"], {AT_A["id"]: "A"}, {}, known)
            return set(aliases.values())
        self.assertEqual(kept({author_id(9)}, (8, 6), (9, 4)), {author_id(9)})
        self.assertEqual(kept((), (8, 4), (9, 6)), {author_id(9)})
        self.assertEqual(kept((), (10, 4), (9, 4)), {author_id(9)})

    def test_names_compatible(self):
        for a, b, same in (("Ida M. Testberg", "Ida Testberg", True), ("I. Testberg", "Ida Testberg", True),
                           ("Åsa Löf-Test", "Asa Lof Test", True), ("Ida Testberg", "Eva Testberg", False),
                           ("Ida Testberg", "Ida Falskman", False), ("Ida M. Testberg", "Ida K. Testberg", False),
                           ("Testberg", "Testberg", False), ("", "Ida Testberg", False)):
            self.assertEqual(shards.names_compatible(a, b), same, (a, b))

    def test_quantum_merges_and_facts_are_used_and_unknown_facts_stay_null(self):
        self.papers(2, slot(1, AT_A))
        self.papers(2, slot(2, AT_A))
        for n in (3, 4, 5):
            self.papers(4, slot(n, AT_A))
        current = {"id": "I", "name": "Now", "country": "SE", "type": "education"}
        known = {"name": "Quantum Name", "orcid": None, "current_institution": current, "global_h_index": 7}
        people = self.export([
            {**known, "id": author_id(1), "merged_from": [author_id(2)], "openalex_works_count": 16},
            {**known, "id": author_id(4), "openalex_works_count": 3, "total_papers": 99},
            {**known, "id": author_id(5), "openalex_works_count": None, "total_papers": 99, "global_h_index": None}])
        one = people[1]
        self.assertEqual((one["name"], one["merged_from"], one["in_quantum"]), ("Quantum Name", [author_id(2)], True))
        self.assertEqual((one["total_papers"], one["field_share"], one["x_raw"], one["x"]), (16, 0.25, -0.5, -0.3333))
        self.assertEqual((one["confidence"], one["global_h_index"], one["current_institution"]), (0.667, 7, current))
        for n in (3, 4, 5):  # not in Quantum, a total smaller than its part, no total
            self.assertEqual([people[n][k] for k in ("total_papers", "field_share", "x", "x_raw")], [None] * 4, n)
        self.assertEqual((people[3]["in_quantum"], people[3]["current_institution"], people[5]["global_h_index"]), (False, None, None))

    def test_y_is_the_quantum_heuristic_and_null_without_evidence(self):
        self.papers(4, slot(1, AT_A), words="a theorem on the device and its laser, in theory on-chip", title="Proof")
        self.papers(4, slot(2, AT_A), words="theory device")
        self.papers(4, slot(3, AT_A), words="nothing here")
        people = self.export()
        texts = [f"{w['display_name']}. {reconstruct_abstract(w['abstract_inverted_index'])}" for w in self.works[:4]]
        expected = builder_thinker_heuristic({"_abstracts": texts, "top_topics": [], "top_keywords": [], "example_titles": []})
        self.assertEqual(people[1]["y_raw"], round(expected, 4))
        self.assertEqual((people[2]["y_raw"], people[2]["y"]), (0, 0))
        self.assertEqual((people[3]["y_raw"], people[3]["y"]), (None, None))

    def test_a_missing_year_or_country_stays_unknown(self):
        nowhere = {k: v for k, v in AT_A.items() if k != "country_code"}
        self.papers(3, slot(1, nowhere), cites=3)
        self.paper(slot(1, nowhere), year=None, cites=5)
        self.papers(4, slot(2, AT_B), year=None)
        people = self.export()
        self.assertEqual((people[1]["country"], people[1]["field_papers"], people[1]["field_h_index"]), (None, 4, 3))
        self.assertEqual(people[1]["yearly"], {"2026": {"papers": 3, "citations": 9}})
        self.assertEqual(self.rows[author_id(1)][0], [4, 0, 5, 1, [], "A title", "10.0/4", True, -1, -1])
        self.assertEqual((people[2]["first_year"], people[2]["last_year"], people[2]["yearly"]), (None, None, {}))
        self.assertEqual((self.file["coverage"]["country"], self.file["coverage"]["last_year"]), (1, 1))

    def test_collaborations_count_a_paper_once_per_person_and_institution(self):
        self.papers(4, slot(1, AT_A), slot(2, AT_A, AT_B), slot(3, ELSEWHERE), slot(4, ELSEWHERE))
        self.export()
        self.assertEqual(self.collaborations[author_id(1)], {
            "top_coauthors": [{"id": author_id(2), "name": "Test Person2", "papers": 4}],
            "top_institutions": [{"name": "Far Away", "papers": 4}, {"name": "Institute B", "papers": 4}]})

    def test_fields_are_separate_and_every_shard_is_written(self):
        self.papers(4, slot(65, AT_A), fields=("photonics", "nanofabrication", "quantum"), subfields=[COMM, NANO[1]])
        self.papers(2, slot(65, AT_A), fields=("nanofabrication",))
        self.papers(9, slot(66, AT_A), fields=("quantum",))
        self.assertEqual({n: p["field_papers"] for n, p in self.export().items()}, {65: 4})
        self.assertEqual({n: (p["field_papers"], p["mix"]["all"]) for n, p in self.export(field="nanofabrication").items()},
                         {65: (6, [0, 1, 0, 0])})
        folder = self.dir / "out" / "nanofabrication" / "person_papers"
        self.assertEqual(sorted(p.name for p in folder.iterdir()), [f"{i:02d}.json" for i in range(64)])
        self.assertEqual(list(shards.read_json(folder / "01.json")), [author_id(65)])

    def test_papers_get_the_position_of_the_fit_and_minus_one_without_one(self):
        self.papers(4, slot(1, AT_A))
        self.export()
        self.assertEqual({tuple(row[8:]) for row in self.rows[author_id(1)]}, {(-1, -1)})
        self.assertEqual(self.report["fields"]["photonics"]["papers_with_position"], 0)
        wids = [w["id"] for w in self.works]
        for field in ("photonics", "nanofabrication"):
            np.savez(self.dir / f"work_umap_{field}.npz", ids=np.array(wids[:3]), xy=np.array([[0, 5], [1, 6], [2, 7]], dtype=np.float32))
        report = people_export.export(self.works_path, self.dir, self.people_path, self.manifest_path, self.topics_path,
                                      self.dir / "out", self.dir)
        rows = shards.read_json(self.dir / "out" / "photonics" / "person_papers" / "01.json")[author_id(1)]
        self.assertEqual([row[8:] for row in rows], [[0, 0], [500, 500], [1000, 1000], [-1, -1]])
        self.assertEqual((report["fields"]["photonics"]["papers"], report["fields"]["photonics"]["papers_with_position"]), (4, 3))

    def test_everyone_has_one_path_by_the_weights_of_all_topics_of_their_papers(self):
        for number in (1, 2):
            self.papers(3, slot(number, AT_A), topics=[LASERS, FIBRES, CELLS])
            self.paper(slot(number, AT_A), topics=[LASERS])
        people = self.export()
        self.assertEqual(sorted(self.taxonomy["people"]), sorted(p["id"] for p in people.values()))
        mine = self.taxonomy["people"][author_id(1)]
        self.assertEqual(mine["tax_path"], ["Physics", "Optics", "Lasers"])
        self.assertEqual([(v["level"], v["share"]) for v in mine["tax_levels"]], [("macro", 0.7), ("meso", 1.0), ("micro", 0.5714)])
        self.assertEqual(mine["tax_evidence"], 4)
        self.assertEqual(self.taxonomy["taxonomy"], {"name": "photonics", "children": [
            {"name": "Physics", "level": "macro", "count": 2, "children": [
                {"name": "Optics", "level": "meso", "count": 2, "children": [{"name": "Lasers", "level": "micro", "count": 2}]}]}]})

    def test_the_snapshot_decides_where_a_topic_belongs(self):
        moved = {**LASERS, "subfield": {"display_name": "Old"}, "field": {"display_name": "Older"}}
        unknown = topic("Unlisted", "Somewhere", "Else", score=0.1)
        for number in (1, 2):
            self.papers(2, slot(number, AT_A), topics=[moved, unknown])
            self.papers(2, slot(number, AT_A), topics=[LASERS])
        self.export()
        mine = self.taxonomy["people"][author_id(1)]
        self.assertEqual(mine["tax_path"], ["Physics", "Optics", "Lasers"])
        self.assertLess(mine["tax_levels"][0]["share"], 1)  # the topic the snapshot lacks still counts, where the paper has it
        coverage = self.taxonomy["coverage"]
        self.assertEqual({k: coverage[k] for k in ("topic_entries", "entries_moved_by_snapshot", "entries_not_in_snapshot", "distinct_topics")},
                         {"topic_entries": 12, "entries_moved_by_snapshot": 4, "entries_not_in_snapshot": 4, "distinct_topics": 2})

    def test_topics_and_subfields_of_one_person_are_left_out_of_the_tree(self):
        self.papers(4, slot(1, AT_A), topics=[LASERS])
        self.papers(4, slot(2, AT_A), topics=[FIBRES])
        self.papers(4, slot(3, AT_A), topics=[CELLS])
        self.export()
        self.assertEqual([self.taxonomy["people"][author_id(n)]["tax_path"] for n in (1, 2, 3)],
                         [["Physics", "Optics"], ["Physics", "Optics"], ["Life"]])
        self.assertEqual(self.taxonomy["coverage"]["people_by_levels"], {"0": 0, "1": 1, "2": 2, "3": 0})

    def test_papers_without_topics_are_reported_and_leave_no_invented_place(self):
        self.papers(4, slot(1, AT_A), topics=[], subfields=[COMM])
        self.papers(3, slot(2, AT_A), topics=[LASERS], year=2010)
        self.papers(1, slot(2, AT_A), topics=[], subfields=[COMM, IMAGING])
        self.export()
        nobody, some = (self.taxonomy["people"][author_id(n)] for n in (1, 2))
        self.assertEqual((nobody["tax_path"], nobody["tax_levels"], nobody["tax_evidence"]), ([], [], 0))
        self.assertEqual((some["tax_path"], some["tax_evidence"]), (["Physics"], 3))
        self.assertEqual(some["in_subfields"], {"all": 1, "last5": 1, "last10": 1})
        self.assertEqual((self.taxonomy["coverage"]["papers"], self.taxonomy["coverage"]["papers_without_topics"]), (8, 5))
        self.assertEqual(self.taxonomy["coverage"]["people_by_levels"], {"0": 1, "1": 1, "2": 0, "3": 0})

    def test_a_paper_counts_once_for_a_person_with_two_merged_profiles(self):
        ids = [slot(1, AT_A, name="Ann Berg", orcid="1"), slot(2, AT_A, name="A. Berg", orcid="1")]
        self.papers(5, *ids, topics=[LASERS])
        self.papers(1, ids[0], topics=[CELLS])
        self.papers(1, ids[1], topics=[CELLS])
        self.export()
        (mine,) = self.taxonomy["people"].values()
        self.assertEqual((mine["tax_evidence"], mine["tax_levels"][0]["share"]), (7, 0.7143))

    def test_nothing_is_written_when_a_total_differs_from_the_manifest(self):
        self.papers(4, slot(1, AT_A))
        self.prepare()
        manifest = shards.read_json(self.manifest_path)
        counts = next(f for f in manifest["fields"] if f["id"] == "photonics")["counts"]
        counts["subfields"][COMM]["profiles"]["last5"]["by_country"]["SE"] = 1
        self.write("manifest.json", manifest)
        with self.assertRaisesRegex(ValueError, r"1 totals differ .* last5 / by_country / SE: None here, 1"):
            people_export.export(self.works_path, self.dir, self.people_path, self.manifest_path, self.topics_path, self.dir / "out")
        self.assertFalse((self.dir / "out").exists())

    def test_scores_of_another_corpus_are_refused(self):
        self.papers(4, slot(1, AT_A))
        self.prepare()
        self.write("works.jsonl", self.works[:3], lines=True)
        with self.assertRaisesRegex(ValueError, "another corpus"):
            people_export.export(self.works_path, self.dir, self.people_path, self.manifest_path, self.topics_path, self.dir / "out")


if __name__ == "__main__":
    unittest.main()
