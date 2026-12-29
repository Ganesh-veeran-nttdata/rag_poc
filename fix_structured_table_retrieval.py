from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parent
folder = ROOT / "02_embedding_and_ingestion" / "sop_v4"
path = folder / "engine.py"
code = path.read_text(encoding="utf-8-sig")

helper = '''
import re
from .labels import Fact, clean

_VERSION_VALUE = r"\\d+(?:\\.\\d+)+(?![\\w]|\\.\\d)"
_VERSION_QUERY = re.compile(r"\\bversion\\s+(" + _VERSION_VALUE + ")", re.I)
_VERSION_ROW = re.compile(r"^Version:\\s*(" + _VERSION_VALUE + r")\\s*$", re.I | re.M)

def find_version_row(records, question):
    q = clean(question)
    requested = set(_VERSION_QUERY.findall(q))
    if not requested:
        return "delegate", None

    rows = []
    for cid, rec in records.items():
        meta = rec["metadata"]
        source = meta.get("source", "")
        if not isinstance(source, str) or not source:
            continue
        name = clean(re.sub(r"\\.docx$", "", source, flags=re.I))
        if not re.search(r"(?<!\\w)" + re.escape(name) + r"(?!\\w)", q):
            continue
        if meta.get("content_type") != "table":
            continue
        matches = _VERSION_ROW.findall(rec["text"])
        if len(matches) == 1:
            rows.append((cid, rec, matches[0], source))

    if not rows:
        return "delegate", None
    if len(requested) != 1 or len(set(s for _, _, _, s in rows)) != 1:
        return "REVIEW", None
    if len(set(re.findall(_VERSION_VALUE, q))) != 1:
        return "REVIEW", None

    value = next(iter(requested))
    candidates = [(cid, r) for cid, r, v, _ in rows if v == value]
    if not candidates:
        return "REVIEW", None

    # A conflicting or uncertain matching row needs manual review.
    if any(r["metadata"].get("requires_validation") is not False
           for _, r in candidates):
        return "REVIEW", None
    def fields(r):
        return clean(r["text"][r["text"].lower().index("version:"):])
    if len({fields(r) for _, r in candidates}) != 1:
        return "REVIEW", None
    cid, rec = min(candidates, key=lambda x: x[0])
    return "exact_table_key", Fact(cid, rec["text"], value, True)
'''

route = '''        table_decision, table_fact = find_version_row(self.records, question)
        if table_decision != "delegate":
            if table_decision == "REVIEW":
                return {
                    "question": question, "status": "REVIEW",
                    "message": "The requested SOP version has missing, conflicting or unverified table evidence.",
                    "retriever_version": _VERSION, "evidence": [],
                    "review_evidence": [], "selection_method": "version_review"
                }
            with self._lock:
                item = self._item(question, table_fact, "table", "exact_table_key")
            return {
                "question": question, "status": "CANDIDATES_FOUND",
                "message": "Exact SOP version row found.",
                "retriever_version": _VERSION, "evidence": [item],
                "review_evidence": [], "selection_method": "exact_table_key"
            }
'''
edits = [
    ("from .labels import choose, index_fields", "from .labels import choose, index_fields\n" + helper),
    ('_VERSION = "sop_exact_labels_v4"', '_VERSION = "sop_structured_retrieval"'),
    ("def _item(self, question, fact):", 'def _item(self, question, fact, kind="paragraph", method="exact_label"):'),
    ('meta.get("content_type") != "paragraph" or', 'meta.get("content_type") != kind or'),
    ('"content_type": "paragraph",', '"content_type": kind,'),
    ('"selection_method": "exact_label", "score_scope":', '"selection_method": method, "score_scope":'),
    ("        decision, fact = choose(self._index, question)", route + "        decision, fact = choose(self._index, question)")
]

if "def find_version_row(" in code:
    print("Structured version lookup already present")
else:
    for old, new in edits:
        if code.count(old) != 1:
            raise ValueError("Unexpected engine layout: " + old)
        code = code.replace(old, new, 1)

    compile(code, str(path), "exec")
    backup = ROOT / "backups" / "engine_before_table_lookup.py"
    backup.parent.mkdir(exist_ok=True)
    if not backup.exists():
        shutil.copy2(path, backup)
    temp = path.with_suffix(".tmp")
    temp.write_text(code, encoding="utf-8")
    temp.replace(path)
    print("Structured version lookup updated successfully")

# Verify the installed implementation against the active index.
import sys
sys.path.insert(0, str(folder.parent))
from sop_v4 import get_retriever
from sop_v4.check import run

engine = get_retriever()
print("Active collection:", engine.collection.name)

print("\n=== VERSION ROW CHECKS ===")
cases = [
    ("T03", "What change was introduced in version 2.4 of the Mode Change SOP?", "2.4", "LW678"),
    ("T04", "What change was introduced in version 2.5 of the Mode Change SOP?", "2.5", "712 reason code"),
    ("T05", "What change was introduced in version 99.99 of the Mode Change SOP?", None, None),
]
passed = 0
for name, question, version, expected in cases:
    result = engine.retrieve(question, top_k=3)
    evidence = result.get("evidence", [])
    if version is None:
        ok = result["status"] == "REVIEW" and not evidence
    else:
        ok = (result["status"] == "CANDIDATES_FOUND" and len(evidence) == 1
              and evidence[0]["source"] == "Mode Change SOP.docx"
              and evidence[0]["content_type"] == "table"
              and evidence[0]["requires_validation"] is False
              and "Version: " + version in evidence[0]["text"]
              and expected.casefold() in evidence[0]["text"].casefold()
              and result.get("selection_method") == "exact_table_key")
    passed += int(ok)
    print(name, "PASS" if ok else "FAIL", "|", result["status"],
          "|", result.get("selection_method", "original"))
    if not ok:
        print("Inspect the active indexed rows and validation metadata.")
print("Version checks passed:", f"{passed}/{len(cases)}")

print("\n=== ORIGINAL REGRESSION CHECKS ===")
regression_ok = run(engine)
sys.exit(0 if passed == len(cases) and regression_ok else 1)

