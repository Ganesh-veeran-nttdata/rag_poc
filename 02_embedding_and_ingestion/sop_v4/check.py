"""VM-only functional checks. Prints metrics, never the SOP content or model answers."""
from __future__ import annotations

import argparse
from pathlib import Path
import re
import sys
from time import perf_counter

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from sop_v4 import get_retriever
from sop_v4.labels import parse, choose

# Expected values belong only to this specific verification fixture, never to the engine.
CASES = [
    ("Q01", "What is required for an agent change request?", "AGENT CHG SOP.docx", ("signed", "owner")),
    ("Q02", "What form is required for an individual agent change?", "AGENT CHG SOP.docx", ("admin6502",)),
    ("Q03", "How is monthly premium converted to quarterly premium?", "Mode Change SOP.docx", ("multiply", "quarterly")),
    ("Q04", "What is the procedure for processing a cancellation queue request?", "Cancel Queues SOP.docx", ("issue instructions", "notes")),
    ("Q05", "How do I access the policy notes during cancel queue processing?", "Cancel Queues SOP.docx", ("f12",)),
    ("Q06", "What is the procedure for applying for a home loan?", None, ()),
    ("Q07", "How do I book an international flight?", None, ()),
    ("Q08", "How do I increase my credit card limit?", None, ()),
    ("Q09", "Who assigns the Agent ID?", "AGENT CHG SOP.docx", ("agent id:", "assigned by the client")),
    ("Q10", "who assigns the Alternate ID?", "AGENT CHG SOP.docx", ("alternate id:", "assigned by lifesys")),
    ("Q11", "Who assigns the Agent Identification Number?", "AGENT CHG SOP.docx", ("agent id:", "assigned by the client")),
    ("Q12", "Who is the Alternate ID assigned by?", "AGENT CHG SOP.docx", ("alternate id:", "assigned by lifesys")),
    ("Q13", "Who is Cristiano Ronaldo?", None, ()),
]


def hit(result, source, tokens):
    if source is None:
        return ("REVIEW" if result["status"] == "REVIEW" and
                not result["evidence"] and not result["review_evidence"] else "-")
    if result["status"] != "CANDIDATES_FOUND":
        return "-"
    for i, item in enumerate(result["evidence"], 1):
        if (item["source"] == source and item["requires_validation"] is False and
                all(token in item["text"].casefold() for token in tokens)):
            return str(i)
    return "-"


def run(engine):
    print(f"Searchable chunks: {len(engine.records)} | distinct labels: {len(engine._index)}")
    failed = []
    for name, question, source, tokens in CASES:
        old = engine.original.retrieve(question, top_k=3)
        tic = perf_counter()
        new = engine.retrieve(question, top_k=3)
        ms = (perf_counter() - tic) * 1000
        before, after = hit(old, source, tokens), hit(new, source, tokens)
        route = new.get("selection_method", "original")
        passed = after != "-"
        if name in {"Q09", "Q10", "Q11", "Q12"}:
            passed = (after == "1" and route == "exact_label" and
                      len(new["evidence"]) == 1 and
                      new["evidence"][0]["text"].lower().startswith(tokens[0]) and
                      new["evidence"][0]["text"].count(":") == 1 and
                      len(new["evidence"][0]["text"].split()) <= 16)
        if before.isdigit() and after.isdigit() and int(after) > int(before):
            passed = False
        if not passed:
            failed.append(name)
        print(f"{name} {'PASS' if passed else 'FAIL'} | old={before} new={after} route={route} {ms:.1f}ms")
        if name == "Q10":
            label = parse(question)[1]
            entries = engine._index.get(label, ())
            print(f"  Label matches: {len(entries)} | eligible: {sum(f.trusted for f in entries)}")
            print("  Decision:", choose(engine._index, question)[0])
            if route == "exact_label":
                item = new["evidence"][0]
                print(f"  Parent diagnostics: semantic={item['similarity']:.4f}, "
                      f"TF-IDF={item['keyword_score']:.4f} (not the original filter trace)")
    print(f"Checks passed: {len(CASES)-len(failed)}/{len(CASES)}")
    if failed:
        print("Review before switching:", ", ".join(failed))
    return not failed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--interactive", action="store_true", help="Shows local evidence in the terminal")
    args = parser.parse_args()
    if not (HERE.parent / "rerank_word_sops_persistent.py").is_file():
        raise SystemExit("Extract sop_v4 inside 02_embedding_and_ingestion, next to rerank_word_sops_persistent.py.")
    engine = get_retriever()
    if not args.interactive:
        return 0 if run(engine) else 1
    while True:
        try:
            question = input("Question (or exit): ").strip()
        except (EOFError, KeyboardInterrupt):
            return 0
        if question.casefold() == "exit":
            return 0
        if not question:
            continue
        result = engine.retrieve(question)
        print(result["status"], result["message"])
        for item in result["evidence"]:
            print(item["rank"], item["source"], item["section"], item["text"])


if __name__ == "__main__":
    sys.exit(main())
