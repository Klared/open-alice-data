"""Which vectors a field's map is made from. A fake encoder: no model, no network and no fit.

    python -m unittest discover -s pipeline/tests
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_field_umap  # noqa: E402
from test_score_subfields import SEP, Encoder, fake_vector  # noqa: E402


def work(name, *fields, title="Title"):
    return {"id": f"https://openalex.org/{name}", "display_name": title and f"{title} {name}", "abstract": "Text", "fields": list(fields)}


class GatherVectors(unittest.TestCase):
    def test_stored_vectors_are_used_only_for_unchanged_texts_and_each_field_gets_its_papers(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            works = [work("W3", "photonics"), work("W1", "photonics", "nanofabrication"), work("W2", "nanofabrication"),
                     work("W4", "quantum"), {**work("W5", "photonics", title=""), "abstract": ""}]
            old = [works[0], {**works[1], "abstract": "Before"}]
            for name, records in (("works.jsonl", works), ("old.jsonl", old)):
                (folder / name).write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
            np.save(folder / "old.npy", np.vstack([fake_vector(f"{w['display_name']}{SEP}{w['abstract']}") for w in old]))
            (folder / "old.json").write_text(json.dumps([w["id"] for w in old]), encoding="utf-8")
            report = build_field_umap.gather_vectors(
                folder / "works.jsonl", ["photonics", "nanofabrication"],
                [(folder / "old.npy", folder / "old.json", folder / "old.jsonl")], folder / "out", {}, Encoder())
            self.assertEqual(report["papers"], {"photonics": 2, "nanofabrication": 2})
            self.assertEqual((report["from_cache"], report["embedded"], report["cache_rejected"]), (1, 2, {"text changed": 1}))
            stored = np.load(folder / "out" / "vectors_photonics.npz")
            self.assertEqual([i.rsplit("/", 1)[1] for i in stored["ids"]], ["W1", "W3"])
            np.testing.assert_array_equal(stored["x"][0], fake_vector(f"Title W1{SEP}Text"))


if __name__ == "__main__":
    unittest.main()
