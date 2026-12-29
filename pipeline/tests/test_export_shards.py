"""Tests with small synthetic works: no corpus, no model and no network.

    python -m unittest discover -s pipeline/tests
"""

import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import export_shards  # noqa: E402

UNIVERSITIES = list(export_shards.read_json(export_shards.UNIVERSITIES).values())
A, B = UNIVERSITIES[:2]
YEAR = 2026


def slot(author, *places):
    return {"author": {"id": author, "display_name": f"Name of {author}"},
            "institutions": [{"id": i, "country_code": cc} for i, cc in places]}


AT_A, AT_B = (A["openalex_institution_id"], "SE"), (B["openalex_institution_id"], "DK")
ELSEWHERE = ("https://openalex.org/I0", "US")


def work(wid, fields, *authorships, year=YEAR):
    return {"id": wid, "display_name": f"Title of {wid}", "publication_year": year, "fields": fields,
            "authorships": list(authorships)}


class ExportShards(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)

    def write(self, name, rows):
        path = self.dir / name
        path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        return path

    def build(self, works, **kwargs):
        manifest, self.coverage = export_shards.build_manifest(works=self.write("works.jsonl", works), current_year=YEAR, **kwargs)
        return manifest, {f["id"]: f for f in manifest["fields"]}

    def copy_config(self, **changes):
        config = {**export_shards.read_json(export_shards.CONFIG), **changes}
        vectors = export_shards.read_json(export_shards.CONFIG)["vectors"]["file"]
        shutil.copy(export_shards.CONFIG.parent / vectors, self.dir / vectors)
        path = self.dir / "config.json"
        path.write_text(json.dumps(config), encoding="utf-8")
        return path

    def scores(self, rows, **changes):
        """A score folder that fits the config, except for `changes` to its manifest."""
        config, order, vectors_sha = export_shards.load_config(export_shards.CONFIG)
        manifest = {"prototype_order": order, "prototype_version": config["prototype_version"],
                    "config": {"sha256": export_shards.sha256(export_shards.CONFIG)},
                    "prototypes": {"sha256": vectors_sha}, **changes}
        (self.dir / "subfield_scores_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        self.write("subfield_scores.jsonl", rows)
        return self.dir

    def test_definitions_only_needs_nothing_but_the_standard_library(self):
        out = self.dir / "shards" / "manifest.json"
        code = ("import runpy, sys; sys.modules['numpy'] = None; script = sys.argv[1]; sys.argv = sys.argv[1:]; "
                "runpy.run_path(script, run_name='__main__')")
        subprocess.run([sys.executable, "-c", code, export_shards.__file__, "--out", str(out)], check=True, capture_output=True)
        text = out.read_text(encoding="utf-8")
        manifest = json.loads(text)
        self.assertEqual(text, json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
        self.assertEqual([p.name for p in out.parent.iterdir()], ["manifest.json"])
        self.assertEqual(list(manifest), ["schema_version", "source", "prototypes", "fields", "membership", "institutions", "overlap"])
        self.assertEqual([(f["id"], f["status"], f["subfield_basis"], f["counts"]) for f in manifest["fields"]], [
            ("quantum", "available", "existing_shares", None),
            ("photonics", "unavailable", "cosine_similarity", None),
            ("nanofabrication", "unavailable", "cosine_similarity", None)])
        self.assertIsNone(manifest["overlap"])
        self.assertIsNone(manifest["institutions"])
        self.assertIsNone(manifest["membership"])
        quantum, *new = manifest["fields"]
        self.assertEqual([s["id"] for s in quantum["subfields"]], ["computing", "communication", "sensing"])
        self.assertEqual([s["id"] for f in new for s in f["subfields"]], manifest["prototypes"]["order"])
        self.assertTrue(all(set(s) == {"id", "name", "definition"} for f in new for s in f["subfields"]))

    def test_children_are_copied_only_when_the_config_has_them(self):
        fields = export_shards.read_json(export_shards.CONFIG)["fields"]
        child = {"id": "photonics.imaging.x", "name": "X", "definition": "D"}
        fields["photonics"][1]["children"] = [{**child, "anchors": ["not exported"]}]
        manifest, _ = export_shards.build_manifest(self.copy_config(fields=fields))
        first, second = manifest["fields"][1]["subfields"][:2]
        self.assertNotIn("children", first)
        self.assertEqual(second["children"], [child])
        self.assertIsNone(manifest["source"]["commit"])  # the copied config is in no git repository

    def test_overlapping_works_count_once_per_field_and_place(self):
        manifest, fields = self.build([
            work("W1", ["quantum", "photonics"], slot("a1", AT_A, AT_B), slot("a2", AT_A)),
            work("W2", ["photonics", "nanofabrication"], slot("a1", AT_A), slot("a3", ELSEWHERE)),
            work("W3", ["photonics"], slot("a3", ELSEWHERE)),
            work("W4", ["quantum"], slot("a4", AT_A)),
        ])
        photonics = fields["photonics"]["counts"]
        self.assertEqual(photonics["works"]["all"], {
            "total": 2, "by_country": {"DK": 1, "SE": 2}, "by_institution": {A["label"]: 2, B["label"]: 1}})
        self.assertEqual((photonics["authorships"], photonics["researchers"]), (3, 2))
        self.assertEqual(manifest["institutions"], {A["label"]: "SE", B["label"]: "DK"})
        self.assertEqual(fields["nanofabrication"]["counts"]["works"]["all"]["total"], 1)
        self.assertEqual((fields["quantum"]["status"], fields["quantum"]["counts"]), ("available", None))
        self.assertEqual({fields[f]["status"] for f in ("photonics", "nanofabrication")}, {"counts_only"})
        self.assertEqual(manifest["overlap"], {"works_total": 4, "works_by_field_combination": {
            "nanofabrication+photonics": 1, "photonics": 1, "photonics+quantum": 1, "quantum": 1}})

    def test_merged_authors_count_as_one_researcher(self):
        works = [work("W1", ["photonics"], slot("a1", AT_A)), work("W2", ["photonics"], slot("a1-old", AT_A))]
        people = self.dir / "people_viz.json"
        people.write_text(json.dumps({"people": [{"id": "a1", "merged_from": ["a1-old"]}, {"id": "a2"}]}), encoding="utf-8")
        for path, researchers in ((None, 2), (people, 1)):
            counts = self.build(works, people=path)[1]["photonics"]["counts"]
            self.assertEqual((counts["authorships"], counts["researchers"]), (2, researchers))

    def test_windows_include_the_current_year(self):
        works = [work(f"W{y}", ["photonics"], slot("a", AT_A), year=y) for y in (2026, 2022, 2021, 2017, 2016, None)]
        counts = self.build(works)[1]["photonics"]["counts"]
        self.assertEqual({w: b["total"] for w, b in counts["works"].items()}, {"all": 6, "last5": 2, "last10": 4})
        self.assertEqual(counts["current_year"], YEAR)

    def test_profiles_follow_the_rules_of_the_app(self):
        def papers(prefix, n, *authorships, year=YEAR):
            return [work(f"{prefix}{i}", ["photonics"], *authorships, year=year) for i in range(n)]

        counts = self.build([
            *papers("few", 3, slot("three-papers", AT_A)),
            *papers("split", 3, slot("three-and-three", AT_A)), *papers("split-b", 3, slot("three-and-three", AT_B)),
            *papers("old", 4, slot("inactive", AT_A), year=2015),
            *papers("both", 4, slot("moved", AT_A), year=2019), *papers("both-b", 5, slot("moved", AT_B), year=2020),
            *papers("abroad", 1, slot("moved", ELSEWHERE), slot("colleague", AT_B), year=2024),
            *papers("unrelated", 1, slot("inactive", ELSEWHERE), slot("colleague", AT_B), year=2024),
        ])[1]["photonics"]["counts"]["profiles"]
        self.assertEqual(counts, {
            "min_works": 4,
            "all": {"total": 2, "by_country": {"DK": 1, "SE": 1}, "by_institution": {A["label"]: 1, B["label"]: 1}},
            "last5": {"total": 1, "by_country": {"DK": 1}, "by_institution": {B["label"]: 1}},
            "last10": {"total": 1, "by_country": {"DK": 1}, "by_institution": {B["label"]: 1}}})

    def test_bad_corpus_rows_are_rejected(self):
        good = work("W1", ["photonics"])
        for rows, message in (([good, good], "duplicate id"), ([{"id": "W1"}], "missing `fields`"),
                              ([work("W1", ["biology"])], "unknown field")):
            with self.assertRaisesRegex(ValueError, message):
                self.build(rows)

    def test_vectors_must_match_the_config(self):
        vectors = export_shards.read_json(export_shards.CONFIG)["vectors"]
        with self.assertRaisesRegex(ValueError, "does not match the hash"):
            export_shards.build_manifest(self.copy_config(vectors={**vectors, "sha256": "0"}))
        fields = export_shards.read_json(export_shards.CONFIG)["fields"]
        fields["photonics"].pop()
        with self.assertRaisesRegex(ValueError, "one row for each of 7"):
            export_shards.build_manifest(self.copy_config(fields=fields))

    def test_subfield_counts_overlap_but_never_exceed_the_field(self):
        c, i, sm, p = (s["id"] for s in export_shards.read_json(export_shards.CONFIG)["fields"]["photonics"])
        cut = {k: v["cutoff"] for k, v in export_shards.read_json(export_shards.MEMBERSHIP)["subfields"].items()}
        nano = [s for s in cut if s.startswith("nano")]
        works = [
            *[work(f"C{n}", ["photonics"], slot("a", AT_A), slot("b", AT_A), year=2010) for n in range(4)],
            work("both", ["photonics", "nanofabrication"], slot("a", AT_A), slot("once", AT_B), year=2024),
            work("title", ["photonics"], slot("b", AT_A), year=2025),
            work("none", ["photonics", "quantum"], slot("b", AT_A), year=2025),
            work("blank", ["photonics"], slot("b", AT_A), year=2025)]

        def row(wid, fields, *member_of, basis="title_abstract"):
            sids = [s for s in cut if s.split(".")[0] in fields]
            return {"id": wid, "fields": fields, "status": "scored", "text_basis": basis,
                    "cosine": {s: cut[s] if s in member_of else cut[s] - 1e-4 for s in sids}}

        rows = [*[row(f"C{n}", ["photonics"], c) for n in range(4)], row("both", works[4]["fields"], c, i, nano[0]),
                row("title", ["photonics"], sm, basis="title_only"), row("none", works[6]["fields"]),
                {"id": "blank", "fields": ["photonics"], "status": "no_text", "text_basis": "none", "cosine": None}]
        manifest, fields = self.build(works, scores=self.scores(rows))
        counts = fields["photonics"]["counts"]
        self.assertEqual(counts["works_by_subfields"], {"none": 1, "one": 4, "several": 1, "title_only": 1, "no_text": 1,
                                                        "invalid_vector": 0, "not_scored": 0})
        self.assertEqual(counts["works"]["all"]["total"], 8)  # the paper in two subfields is one paper of the field
        self.assertEqual({s: x["works"]["all"]["total"] for s, x in counts["subfields"].items()}, {c: 5, i: 1, sm: 0, p: 0})
        self.assertEqual(counts["subfields"][c]["works"]["last5"], {
            "total": 1, "by_country": {"DK": 1, "SE": 1}, "by_institution": {A["label"]: 1, B["label"]: 1}})
        # a and b are researchers of the field; "once" has too few papers. b's paper on c is too old for the last 5 years.
        people = {s: [x["profiles"][w]["total"] for w in ("all", "last5")] for s, x in counts["subfields"].items()}
        self.assertEqual(people, {c: [2, 1], i: [1, 1], sm: [0, 0], p: [0, 0]})
        self.assertEqual([counts["profiles"][w]["total"] for w in ("all", "last5")], [2, 2])
        self.assertEqual(fields["nanofabrication"]["counts"]["subfields"][nano[0]]["works"]["all"]["total"], 1)
        self.assertTrue(manifest["membership"]["provisional"])
        self.assertNotIn("cosine\":", json.dumps(manifest))

        stale = self.dir / "policy.json"
        stale.write_text(json.dumps({**export_shards.read_json(export_shards.MEMBERSHIP), "vectors_sha256": "0"}), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "other prototypes"):
            self.build(works, scores=self.scores(rows), membership=stale)

    def test_scores_are_checked_but_never_exported(self):
        ids = [s["id"] for s in export_shards.read_json(export_shards.CONFIG)["fields"]["photonics"]]
        works = [work("W1", ["photonics", "quantum"], slot("a", AT_A)), work("W2", ["photonics"]), work("W3", ["quantum"])]
        good = {"id": "W1", "fields": ["photonics", "quantum"], "status": "scored", "text_basis": "title_abstract", "cosine": dict.fromkeys(ids, 0.123)}
        empty = [{"id": "W2", "fields": ["photonics"], "status": "no_text", "cosine": None},
                 {"id": "W3", "fields": ["quantum"], "status": "no_scorable_field", "cosine": None}]
        manifest, _ = self.build(works, scores=self.scores([good, *empty]))
        self.assertEqual(self.coverage["photonics"], {"works": 2, "scored": 1})
        self.assertNotIn("0.123", json.dumps(manifest))

        for rows, message in (
                ([good, good], "duplicate id"),
                ([{**good, "id": "W9"}], "not in the corpus"),
                ([{**good, "fields": ["photonics"]}], "fields differ"),
                ([{**good, "cosine": dict.fromkeys(ids[1:], 0.5)}], "not those of the subfields"),
                ([{**good, "cosine": {**good["cosine"], ids[0]: float("nan")}}], "between -1 and 1"),
                ([{**good, "cosine": {**good["cosine"], ids[0]: 1.1}}], "between -1 and 1"),
                ([{**good, "cosine": None}], "does not fit")):
            with self.assertRaisesRegex(ValueError, message):
                self.build(works, scores=self.scores(rows))
        order = export_shards.load_config(export_shards.CONFIG)[1]
        for change, message in (({"prototype_order": order[::-1]}, "order"), ({"prototype_version": "1.0.0"}, "version"),
                                ({"config": {"sha256": "0"}}, "config sha256"),
                                ({"prototypes": {"sha256": "0"}}, "prototypes sha256")):
            with self.assertRaisesRegex(ValueError, message):
                self.build(works, scores=self.scores([good], **change))

    def test_output_holds_no_personal_data(self):
        manifest, _ = self.build([work("W-secret", ["photonics"], slot("author-secret", AT_A))])
        text = json.dumps(manifest)
        for private in ("secret", "Title of", "Name of"):
            self.assertNotIn(private, text)


if __name__ == "__main__":
    unittest.main()
