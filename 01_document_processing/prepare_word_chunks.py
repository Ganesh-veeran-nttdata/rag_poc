import json
import hashlib
from pathlib import Path
from collections import Counter
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "processed_documents"
INPUT = BASE / "cleaned_documents"
OUTPUT = BASE / "word_chunks.json"
MODEL = ROOT / "models" / "bge-base-en-v1.5"

MAX_TOKENS = 350
OVERLAP = 50

tokenizer = AutoTokenizer.from_pretrained(
    str(MODEL),
    local_files_only=True,
    trust_remote_code=False,
    use_fast=True
)

if not tokenizer.is_fast:
    raise RuntimeError("Fast tokenizer required.")

chunks = []


def token_count(text):
    return len(tokenizer.encode(
        text,
        add_special_tokens=True,
        verbose=False
    ))


def split_text(text, prefix):
    """Split long content without decoding tokens."""

    text = text.strip()

    if not text:
        return

    budget = MAX_TOKENS - token_count(prefix) - 4

    if budget <= OVERLAP:
        raise ValueError("Section heading is too long.")

    while text:

        if token_count(prefix + text) <= MAX_TOKENS:
            yield text
            break

        offsets = tokenizer(
            text,
            add_special_tokens=False,
            return_offsets_mapping=True,
            verbose=False
        )["offset_mapping"]

        end = min(budget, len(offsets))

        while end > 0:
            part = text[:offsets[end - 1][1]].strip()

            if token_count(prefix + part) <= MAX_TOKENS:
                break

            end -= 1

        if end <= OVERLAP:
            raise ValueError("Unable to split content safely.")

        yield part

        text = text[offsets[end - OVERLAP][0]:].strip()


def format_row(row):

    if isinstance(row, dict):
        cells = row.get("cells", row)

        if isinstance(cells, dict):
            return json.dumps(cells, ensure_ascii=False)

    else:
        cells = row

    if isinstance(cells, list):
        return " | ".join(
            str(cell.get("text", cell))
            if isinstance(cell, dict)
            else str(cell)
            for cell in cells
        )

    return str(cells)


def process_document(doc):

    source = doc["source"]
    title = Path(source).stem
    heading = ""
    number = 0

    pending = []
    document_chunks = []

    def make_prefix():

        prefix = f"Document: {title}\n"

        if heading:
            prefix += f"Section: {heading}\n"

        return prefix + "\n"

    def save(text, refs, kind, validation=False,
             table_number=None, row_number=None):

        nonlocal number

        if not text.strip():
            return

        full_text = make_prefix() + text.strip()
        size = token_count(full_text)

        if size > MAX_TOKENS:
            raise ValueError(
                f"Token limit exceeded in {source}: {size}"
            )

        number += 1

        chunk_id = hashlib.sha256(
            f"{source}:{number}:{full_text}".encode("utf-8")
        ).hexdigest()[:24]

        document_chunks.append({
            "chunk_id": chunk_id,
            "source_document": source,
            "chunk_number": number,
            "section": heading,
            "content_type": kind,
            "text": full_text,
            "token_count": size,
            "positions": sorted({
                r["position"] for r in refs
            }),
            "image_ids": sorted({
                r["image_id"] for r in refs
                if r.get("image_id")
            }),
            "table_number": table_number,
            "row_number": row_number,
            "requires_validation": validation
        })

    def flush():

        if pending:
            save(
                "\n\n".join(b["text"] for b in pending),
                pending,
                "paragraph"
            )

            pending.clear()

    for block in doc["blocks"]:

        kind = block["type"]

        if kind == "paragraph":

            text = block.get("text", "").strip()

            if not text:
                continue

            style = str(block.get("style", "")).lower()

            if style.startswith("heading") or style == "title":

                flush()

                if token_count(text) <= 60:
                    heading = text
                    save(text, [block], "heading")
                    continue

            candidate = "\n\n".join(
                [b["text"] for b in pending] + [text]
            )

            if token_count(make_prefix() + candidate) > MAX_TOKENS:
                flush()

            if token_count(make_prefix() + text) > MAX_TOKENS:

                for part in split_text(text, make_prefix()):
                    save(part, [block], "paragraph")

            else:
                pending.append(block)

        elif kind == "table":

            flush()

            rows = block.get("rows", [])
            table_no = block.get("table_number")

            formatted = [format_row(row) for row in rows]

            table_text = (
                f"Table {table_no}\n" +
                "\n".join(formatted)
            )

            if token_count(make_prefix() + table_text) <= MAX_TOKENS:

                save(
                    table_text,
                    [block],
                    "table",
                    table_number=table_no
                )


            else:

                def aligned_cells(record):
                    cells = record.get("cells", [])
                    if not isinstance(cells, list):
                        return None
                    if not all(isinstance(c, str) for c in cells):
                        return None
                    if record.get("grid_cols_before", 0) != 0:
                        return None
                    if record.get("grid_cols_after", 0) != 0:
                        return None
                    return [" ".join(c.split()) for c in cells]

                headers = aligned_cells(rows[0])

                valid_headers = bool(
                    headers and all(headers)
                    and len(set(h.casefold() for h in headers)) == len(headers)
                )

                for index, record in enumerate(rows, 1):

                    values = aligned_cells(record)

                    complete = bool(
                        valid_headers and values
                        and len(values) == len(headers)
                        and any(values)
                        and index > 1
                    )

                    row_text = f"Table {table_no}, Row {index}\n"

                    if complete:
                        row_text += "\n".join(
                            f"{h}: {v or '[blank]'}"
                            for h, v in zip(headers, values)
                        )
                    else:
                        row_text += (
                            "First row: " + formatted[0]
                            + "\nRow values: " + formatted[index - 1]
                        )

                    fits = token_count(make_prefix() + row_text) <= MAX_TOKENS

                    parts = [row_text] if fits else split_text(
                        row_text, make_prefix()
                    )

                    for part in parts:
                        save(
                            part,
                            [block],
                            "table",
                            validation=not (complete and fits),
                            table_number=table_no,
                            row_number=index
                        )

        elif kind == "image_ocr":

            flush()

            text = block.get("text", "").strip()

            if not text:
                continue

            for part in split_text(text, make_prefix()):

                save(
                    part,
                    [block],
                    "image_ocr",
                    validation=True
                )

        else:
            raise ValueError(f"Unsupported block type: {kind}")

    flush()

    return document_chunks


files = sorted(INPUT.glob("*_cleaned.json"))

if not files:
    raise FileNotFoundError("No cleaned documents found.")

for file in files:

    document = json.loads(
        file.read_text(encoding="utf-8-sig")
    )

    result = process_document(document)

    if not result:
        raise ValueError(f"No chunks generated for {file.name}")

    chunks.extend(result)

    print("=" * 55)
    print("Document:", document["source"])
    print("Total chunks:", len(result))

    counts = Counter(
        chunk["content_type"] for chunk in result
    )

    for kind, count in counts.items():
        print(f"{kind}: {count}")


ids = [c["chunk_id"] for c in chunks]

if len(ids) != len(set(ids)):
    raise ValueError("Duplicate chunk IDs detected.")

if any(c["token_count"] > MAX_TOKENS for c in chunks):
    raise ValueError("Token validation failed.")

if any(not c["text"].strip() for c in chunks):
    raise ValueError("Empty chunks detected.")

temporary = OUTPUT.with_suffix(".tmp")

temporary.write_text(
    json.dumps(chunks, indent=2, ensure_ascii=False),
    encoding="utf-8"
)

temporary.replace(OUTPUT)

print("\n========== CHUNKING SUMMARY ==========")
print("Documents processed:", len(files))
print("Total chunks:", len(chunks))
print("Maximum tokens:", max(c["token_count"] for c in chunks))
print("Average tokens:", round(
    sum(c["token_count"] for c in chunks) / len(chunks), 2
))
print("Requires validation:", sum(
    c["requires_validation"] for c in chunks
))
print("Duplicate IDs: 0")
print("Empty chunks: 0")
print("Output:", OUTPUT)
print("Chunking completed successfully")