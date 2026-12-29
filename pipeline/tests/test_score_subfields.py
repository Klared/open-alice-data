"""Deterministic tests with a fake encoder: no model and no network.

    python -m unittest discover -s pipeline/tests
"""

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import score_subfields  # noqa: E402
from build_subfield_prototypes import combine  # noqa: E402

SEP = "[SEP]"


def fake_vector(text):
    if "ZERO" in text:
        return np.zeros(8, dtype=np.float32)
    if "NAN" in text:
        return np.full(8, np.nan, dtype=np.float32)
    seed = int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:4], "big")
    return np.random.default_rng(seed).normal(size=8).astype(np.float32)


class Encoder:
    def __init__(self):
        self.encoded = []

    def __call__(self, encoder):
        def embed(texts, desc=""):
            self.encoded += texts
            return np.vstack([fake_vector(t) for t in texts])

        return embed, SEP, "fake"


class ScoreSubfields(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)

    def write(self, records, name="works.jsonl"):
        path = self.dir / name
        path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
        return path

    def score(self, records, out="out", **kwargs):
        encoder = Encoder()
        if "config_path" not in kwargs:
            config = json.loads(score_subfields.CONFIG.read_text(encoding="utf-8"))
            del config["vectors"]  # the stored ones have the real model's dimension
            kwargs["config_path"] = self.write_config(config)
        manifest = score_subfields.run(self.write(records), self.dir / out, encoder_loader=encoder, **kwargs)
        lines = (self.dir / out / "subfield_scores.jsonl").read_text(encoding="utf-8").splitlines()
        return {r["id"]: r for r in map(json.loads, lines)}, manifest, encoder

    def write_config(self, config):
        path = self.dir / "config.json"
        path.write_text(json.dumps(config), encoding="utf-8")
        return path

    def cache(self, rows, works, ids=None):
        emb, ids_path = self.dir / "cache.npy", self.dir / "cache_ids.json"
        np.save(emb, np.vstack(list(rows.values())))
        ids_path.write_text(json.dumps(ids or list(rows)), encoding="utf-8")
        return [(emb, ids_path, self.write(works, "pool.jsonl"))]

    def test_scores_every_subfield_of_each_field_independently(self):
        work = {"id": "W1", "display_name": "T", "abstract": "A", "fields": ["quantum", "photonics", "nanofabrication"]}
        rows, manifest, _ = self.score([work, {**work, "id": "W2", "fields": ["photonics"]}])
        self.assertEqual(len(rows["W1"]["cosine"]), 8)
        self.assertEqual(len(rows["W2"]["cosine"]), 4)
        for sid, value in rows["W2"]["cosine"].items():
            self.assertEqual(rows["W1"]["cosine"][sid], value)  # other fields do not change a score
        self.assertEqual(set(rows["W1"]), {"id", "text_basis", "fields", "status", "vector_source", "cosine"})
        prototypes = np.load(self.dir / "out" / "subfield_prototypes.npy")
        self.assertEqual(prototypes.shape, (8, 8))
        np.testing.assert_allclose(np.linalg.norm(prototypes, axis=1), 1, rtol=1e-6)
        ids = json.loads((self.dir / "out" / "subfield_prototype_ids.json").read_text(encoding="utf-8"))
        self.assertEqual(ids, manifest["prototype_order"])
        vector = fake_vector(f"T{SEP}A")
        self.assertAlmostEqual(rows["W1"]["cosine"][ids[0]], float(prototypes[0] @ vector / np.linalg.norm(vector)), 5)

    def test_prototype_is_renormalized_mean_of_normalized_anchors(self):
        vectors = {"a": [2.0, 0.0], "b": [0.0, 5.0]}
        got = score_subfields.build_prototypes([{"anchors": ["a", "b"]}], lambda t, desc: np.array([vectors[x] for x in t]))
        np.testing.assert_allclose(got, [[2 ** -0.5, 2 ** -0.5]])

    def test_runs_are_identical(self):
        records = [{"id": "W1", "display_name": "T", "abstract": "A", "fields": ["photonics"]}]
        self.score(records, "a")
        self.score(records, "b")
        for name in ("subfield_scores.jsonl", "subfield_scores_manifest.json", "subfield_prototypes.npy"):
            self.assertEqual((self.dir / "a" / name).read_bytes(), (self.dir / "b" / name).read_bytes())

    def test_missing_data_gives_a_status_and_no_scores(self):
        rows, manifest, _ = self.score([
            {"id": "empty", "display_name": " ", "abstract": None, "fields": ["photonics"]},
            {"id": "quantum", "display_name": "T", "fields": ["quantum"]},
            {"id": "unknown", "display_name": "T", "fields": ["biology"]},
            {"id": "nofield", "display_name": "T"},
            {"id": "zero", "display_name": "ZERO", "fields": ["photonics"]},
            {"id": "nan", "display_name": "NAN", "fields": ["photonics"]},
            {"id": "title", "display_name": "T", "fields": ["photonics"]},
            {"id": "inverted", "abstract_inverted_index": {"light": [0]}, "fields": ["photonics"]},
        ])
        self.assertEqual({w: r["status"] for w, r in rows.items()}, {
            "empty": "no_text", "quantum": "no_scorable_field", "unknown": "no_scorable_field",
            "nofield": "no_scorable_field", "zero": "invalid_vector", "nan": "invalid_vector",
            "title": "scored", "inverted": "scored"})
        self.assertEqual([w for w, r in rows.items() if r["cosine"]], ["title", "inverted"])
        self.assertEqual(rows["title"]["text_basis"], "title_only")
        self.assertEqual(rows["inverted"]["text_basis"], "abstract_only")
        self.assertEqual(manifest["counts"]["title_only"], 6)

    def test_field_option_applies_only_to_records_without_a_field_list(self):
        rows, _, _ = self.score([{"id": "a", "display_name": "T"}, {"id": "b", "display_name": "T", "fields": []}],
                                default_field="photonics")
        self.assertEqual((rows["a"]["status"], rows["b"]["status"]), ("scored", "no_scorable_field"))

    def test_duplicate_input_ids_are_rejected(self):
        with self.assertRaises(ValueError):
            self.score([{"id": "a", "display_name": "T"}] * 2)

    def test_cache_is_used_only_for_unchanged_text(self):
        same = {"id": "same", "display_name": "T", "abstract": "A", "fields": ["photonics"]}
        changed = {**same, "id": "changed", "abstract": "new"}
        absent = {**same, "id": "absent"}
        vectors = {w: fake_vector(f"T{SEP}A") for w in ("same", "changed", "absent")}
        caches = self.cache(vectors, [same, {**changed, "abstract": "old"}])
        rows, manifest, encoder = self.score([same, changed, absent], caches=caches)
        self.assertEqual({w: r["vector_source"] for w, r in rows.items()},
                         {"same": "cache", "changed": "encoded", "absent": "encoded"})
        self.assertEqual(manifest["vectors"]["cache_rejected"], {"text changed": 1, "not in the cache's works file": 1})
        self.assertIn(f"T{SEP}new", encoder.encoded)

    def test_cache_that_does_not_match_the_encoder_is_rejected(self):
        work = {"id": "a", "display_name": "T", "abstract": "A", "fields": ["photonics"]}
        with self.assertRaisesRegex(ValueError, "differ from fresh"):
            self.score([work], caches=self.cache({"a": fake_vector("something else")}, [work]))

    def test_cache_with_mismatched_rows_is_rejected(self):
        work = {"id": "a", "display_name": "T", "fields": ["photonics"]}
        caches = self.cache({"a": fake_vector("x")}, [work], ids=["a", "b"])
        with self.assertRaisesRegex(ValueError, "does not fit"):
            self.score([work], caches=caches)

    def test_stored_prototype_vectors_are_loaded_only_with_a_matching_hash(self):
        config = json.loads(score_subfields.CONFIG.read_text(encoding="utf-8"))
        np.save(self.dir / "p.npy", np.eye(8))
        config["vectors"] = {"file": "p.npy", "sha256": score_subfields.sha256(self.dir / "p.npy")}
        work = {"id": "a", "display_name": "T", "abstract": "A", "fields": ["photonics"]}
        rows, _, _ = self.score([work], config_path=self.write_config(config))
        vector = fake_vector(f"T{SEP}A")
        self.assertAlmostEqual(rows["a"]["cosine"]["photonics.imaging"], float(vector[1] / np.linalg.norm(vector)), 5)
        config["vectors"]["sha256"] = "0"
        with self.assertRaisesRegex(ValueError, "does not match"):
            self.score([work], config_path=self.write_config(config))

    def test_built_prototypes_separate_the_tagged_papers(self):
        papers = score_subfields.unit_rows(np.random.default_rng(0).normal(size=(40, 8)))[0]
        tags = np.column_stack([papers[:, 0] > 0, papers[:, 1] > 0])
        build = {"anchor_weight": 0.5, "centre_weight": 0.5, "C": 10}
        got = combine(np.eye(8)[2:4], papers, tags, build)
        np.testing.assert_allclose(np.linalg.norm(got, axis=1), 1)
        for k in range(2):
            scores = papers @ got[k]
            self.assertGreater(scores[tags[:, k]].mean(), scores[~tags[:, k]].mean())


if __name__ == "__main__":
    unittest.main()
