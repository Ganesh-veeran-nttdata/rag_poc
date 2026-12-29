"""Find short, explicitly labelled facts without interpreting tables or OCR."""
from __future__ import annotations

import re
import unicodedata
from collections import defaultdict
from dataclasses import dataclass

# A label must begin at a paragraph boundary, or follow a sentence boundary.
# Preserve the actual words and punctuation for the model and the user.
_LABEL = r"[A-Za-z0-9][A-Za-z0-9 /&()_'’–\-]{0,63}"
_BOUNDARY = re.compile(
    rf"\n+|(?<=[.!?])[ \t]+(?={_LABEL}:)|[ \t]{{2,}}(?={_LABEL}:)"
)
_FIELD = re.compile(rf"(?P<label>{_LABEL}):[ \t]*(?P<value>.+)")
_PREFIX = re.compile(r"\ADocument:[^\n]*\nSection:[^\n]*\n+", re.I)
_QUESTIONS = (
    ("assign", r"who (?:assigns?|assigned|is responsible for assigning) (.+)"),
    ("assign", r"(?:by whom (?:is|was)|who (?:is|was)) (.+?) assigned(?: by)?"),
    ("define", r"what does (.+?) (?:mean|stand for)"),
    ("define", r"(?:what is the (?:definition|meaning|full form) of|define|what is) (.+)"),
)
_ASSIGN = re.compile(r"\bassigned\s+by\s+[\w]", re.I)
# Only use a single, explicit statement as an assignment fact.
_UNSAFE = re.compile(
    r"\b(?:not|never|isn['’]t|wasn['’]t|if|unless|except|may|might|could|depending|"
    r"either|sometimes|however|instead|when|only|otherwise|but|or)\b", re.I
)


def clean(value: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", value).split()).casefold()


def key(value: str) -> str:
    value = re.sub(r"^(?:the|an|a) ", "", clean(value))
    return re.sub(r"\bidentification number\b", "id", value)


def parse(question: str) -> tuple[str, str] | None:
    text = clean(question).rstrip(" ?!.")
    for intent, pattern in _QUESTIONS:
        match = re.fullmatch(pattern, text)
        if match:
            label = key(match[1])
            if len(label) <= 64 and 1 <= len(label.split()) <= 8:
                return intent, label
    return None


def body(text: str) -> str:
    return _PREFIX.sub("", text.replace("\r\n", "\n").replace("\r", "\n").strip())


@dataclass(frozen=True)
class Fact:
    cid: str
    line: str
    value: str
    trusted: bool


def index_fields(records: dict) -> dict[str, tuple[Fact, ...]]:
    grouped = defaultdict(list)
    for cid, record in records.items():
        meta = record["metadata"]
        if meta.get("content_type") != "paragraph":
            continue
        # Missing or non-boolean flags never authorize a recovered passage.
        usable = meta.get("requires_validation") is False and bool(meta.get("source"))
        for line in _BOUNDARY.split(body(record["text"])):
            line = line.strip()
            field = _FIELD.fullmatch(line)
            if not field or len(field["label"].split()) > 8:
                continue
            label = key(field["label"])
            value = field["value"].strip()
            if label and value and label not in {"document", "section"}:
                grouped[label].append(Fact(cid, line, value, usable))
    return {label: tuple(items) for label, items in grouped.items()}


def choose(index, question):
    """Return (decision, fact). 'delegate' preserves the original retrieval route."""
    parsed = parse(question)
    if not parsed:
        return "delegate", None
    intent, label = parsed
    facts = index.get(label, ())
    if not facts:
        # "ID" alone, for example, may refer to multiple different labels.
        if intent == "assign" and sum(k.endswith(" " + label) for k in index) > 1:
            return "ambiguous_label", None
        return "delegate", None
    trusted = [f for f in facts if f.trusted]
    if not trusted:
        return "unverified_label", None
    values = {clean(f.value).rstrip(". ") for f in trusted}
    if len(values) != 1:
        return "conflicting_definitions", None
    fact = min(trusted, key=lambda f: f.cid)
    # Do not trim multi-part rules, fragments or lists into misleading answers.
    if (len(fact.value) > 240 or re.search(r"[.!?]\s+|[:;]|\.\.\.|…", fact.value)
            or fact.value.endswith((",", "-", "–", "/"))):
        return "delegate", None
    if intent == "assign":
        if len(_ASSIGN.findall(fact.value)) != 1 or _UNSAFE.search(fact.value):
            return "assignment_needs_review", None
    elif _UNSAFE.search(fact.value):
        return "delegate", None
    return "exact_label", fact
