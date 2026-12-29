"""Synthetic regression tests. No network, VM, model or actual Chroma collection required."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sop_v4 import LabelRetriever
from sop_v4.preview import make_copy


A = "Agent ID: Agent identification number as assigned by the client."
B = "Alternate ID: Agent identification number assigned by LifeSys."
Q = "Who assigns the Alternate ID?"


def row(text, flag=False, kind="paragraph", source="Fixture.docx"):
    return {"text": "Document: Fixture\nSection: Definitions\n\n" + text,
            "metadata": {"source": source, "content_type": kind, "section": "Definitions",
                         "positions": "[1, 3]", "image_ids": "[]", "requires_validation": flag}}


class Fake:
    def __init__(self, records):
        self.records = records
        self.config = {}
        self.model = object()
        self.record_count = len(records)
        self.body_vectors = {key: np.array([0., 1.]) for key in records}
        self.collection = SimpleNamespace(get=lambda ids, include: {"ids": ids, "embeddings": [[0., 1.]]})
        self.base = SimpleNamespace(embed_query=lambda q: np.array([1., 0.]))
        self.calls = []
        self.result = dict(status="REVIEW", evidence=[], review_evidence=[], message="no matches")

    @staticmethod
    def structure_adjustment(*args):
        return 0

    def retrieve(self, question, top_k):
        self.calls.append((question, top_k))
        return self.result


def build(*rows):
    return LabelRetriever(Fake({str(i): record for i, record in enumerate(rows)}))


class RetrievalTests(unittest.TestCase):
    def setUp(self):
        self.engine = build(row(A + "\n\n" + B + "\n\nRequirements\nUnrelated data."))

    def test_correct_line_under_low_semantic_score(self):
        result = self.engine.retrieve(Q)
        self.assertEqual(result["status"], "CANDIDATES_FOUND")
        self.assertEqual(len(result["evidence"]), 1)
        item = result["evidence"][0]
        self.assertEqual(item["text"], B)
        self.assertEqual(item["similarity"], 0.0)
        self.assertEqual(item["positions"], [1, 3])
        self.assertEqual(item["chunk_id"], "0")
        self.assertEqual(item["rank"], 1)
        self.assertEqual(item["source"], "Fixture.docx")
        self.assertFalse(item["requires_validation"])

    def test_wrapped_baseline(self):
        engine = self.engine.original
        engine.base.records = engine.records
        engine.base.collection = engine.collection
        del engine.records, engine.collection
        new = LabelRetriever(engine)
        self.assertEqual(new.retrieve(Q)["evidence"][0]["text"], B)

    def test_different_id(self):
        self.assertEqual(self.engine.retrieve("Who assigns the Agent ID?")["evidence"][0]["text"], A)

    def test_long_name_spacing(self):
        result = self.engine.retrieve("  WHO   assigns THE   AGENT identification number ? ")
        self.assertEqual(result["evidence"][0]["text"], A)

    def test_passive_and_flattened(self):
        for sep in (" ", "  ", "\n", "\r\n", "\n\n"):
            with self.subTest(sep=repr(sep)):
                engine = build(row(sep.join([A, B, "Permission: staff only."])))
                for q in ("By whom is the Alternate ID assigned?", "Who is the Alternate ID assigned by?"):
                    self.assertEqual(engine.retrieve(q)["evidence"][0]["text"], B)

    def test_changed_value_without_retraining(self):
        line = "Ticket Code: Reference assigned by the support desk."
        self.assertEqual(build(row(line)).retrieve("Who assigns the Ticket Code?")["evidence"][0]["text"], line)

    def test_acronym(self):
        engine = build(row("FOP: Field Operations Procedure\n\nDD: Daily dispatch"))
        self.assertEqual(engine.retrieve("What does FOP stand for?")["evidence"][0]["text"],
                         "FOP: Field Operations Procedure")

    def test_conflict(self):
        eng = build(row(B), row("Alternate ID: Reference assigned by someone else.", source="New.docx"))
        self.assertEqual(eng.retrieve(Q)["selection_method"], "conflicting_definitions")
        self.assertFalse(eng.retrieve(Q)["evidence"])

    def test_never_promotes_unsafe_evidence(self):
        for flag in (True, "False", None, 0):
            with self.subTest(flag=flag):
                eng = build(row(B, flag=flag))
                self.assertEqual(eng.retrieve(Q)["status"], "REVIEW")
                self.assertFalse(eng.retrieve(Q)["evidence"])

    def test_image_table_remain_separate(self):
        for typ in ("image_ocr", "table"):
            eng = build(row(B, flag=True, kind=typ))
            eng.original.result["review_evidence"] = [{"requires_validation": True, "text": B}]
            self.assertIs(eng.retrieve(Q), eng.original.result)
            self.assertFalse(eng.retrieve(Q)["evidence"])

    def test_same_definition_deduplicated(self):
        self.assertEqual(len(build(row(B), row(B)).retrieve(Q)["evidence"]), 1)

    def test_incomplete_question(self):
        self.assertEqual(self.engine.retrieve("Who assigns the ID?")["status"], "REVIEW")

    def test_assignment_qualifiers(self):
        for text in ("not assigned by QA.", "assigned by HR if approved.", "assigned by finance or admin."):
            eng = build(row("Alternate ID: Number " + text))
            self.assertFalse(eng.retrieve(Q)["evidence"])

    def test_leave_procedure_to_baseline(self):
        question = "What are the steps for cancellation?"
        self.engine.original.result = {"status": "CANDIDATES_FOUND", "evidence": [{"text": "Step 1"}]}
        self.assertIs(self.engine.retrieve(question, 7), self.engine.original.result)
        self.assertEqual(self.engine.original.calls, [(question, 7)])

    def test_preserve_original_negative_decision(self):
        for q in ("Who is Cristiano Ronaldo?", "What is the procedure for applying for a home loan?",
                  "Who assigns a completely different identifier?"):
            self.assertIs(self.engine.retrieve(q), self.engine.original.result)
            self.assertEqual(self.engine.original.calls[-1][0], q)

    def test_invalid_arguments(self):
        for q, k in [(None, 3), ("", 2), ("   ", 1), ("x"*2001, 2), (Q, 0), (Q, True), (Q, 22)]:
            with self.assertRaises((ValueError, TypeError)):
                self.engine.retrieve(q, k)

    def test_detect_missing_source_vector(self):
        self.engine.collection.get = lambda **kw: {"ids": []}
        with self.assertRaises(ValueError):
            self.engine.retrieve(Q)

    def test_no_false_label_on_compound_request(self):
        self.assertIs(self.engine.retrieve("Who assigns the Agent ID and Alternate ID?"),
                      self.engine.original.result)

    def test_no_mixed_definition_for_missing_flag(self):
        stored = row(B)
        del stored["metadata"]["requires_validation"]
        self.assertEqual(build(stored).retrieve(Q)["status"], "REVIEW")

    def test_repeated_assignment_needs_review(self):
        eng = build(row("Alternate ID: Assigned by X and assigned by Y."))
        self.assertEqual(eng.retrieve(Q)["status"], "REVIEW")

    def test_short_acronym_no_tfidf_vocabulary(self):
        stored = row("IT: A")
        stored["metadata"]["section"] = ""
        eng = build(stored)
        self.assertEqual(eng.retrieve("What is IT?")["evidence"][0]["text"], "IT: A")

    def test_preview_preserves_original(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            raw = b"import streamlit as st\r\nfrom rerank_word_sops_persistent import get_retriever\r\n"
            src = folder / "tester.py"
            src.write_bytes(raw)
            dest = make_copy(src.name, folder)
            self.assertEqual(src.read_bytes(), raw)
            self.assertEqual(dest.read_bytes(), raw.replace(b"rerank_word_sops_persistent", b"sop_v4"))
            with self.assertRaises(FileExistsError):
                make_copy(src.name, folder)

    def test_preview_refuses_wrong_import(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            src = folder / "tester.py"
            src.write_text("import streamlit as st\nfrom other import get_retriever\n")
            with self.assertRaises(ValueError):
                make_copy(src.name, folder)
            self.assertFalse((folder/"tester_v4.py").exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
