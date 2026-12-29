from pathlib import Path
import json

from docx import Document
from docx.text.paragraph import Paragraph
from docx.table import Table

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "synthetic_data"

OUTPUT_DIR = (
    ROOT / "processed_documents" / "word_extraction"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

files = sorted(DATA_DIR.rglob("*.docx"))

print("Total Word documents:", len(files))

for file in files:

    document = Document(file)

    blocks = []
    paragraph_count = 0
    table_count = 0
    word_count = 0

    for position, item in enumerate(
        document.iter_inner_content(), start=1
    ):

        # Extract paragraphs
        if isinstance(item, Paragraph):

            text = item.text.strip()

            if not text:
                continue

            paragraph_count += 1
            word_count += len(text.split())

            blocks.append({
                "position": position,
                "type": "paragraph",
                "style": item.style.name if item.style else "",
                "text": text
            })

        # Extract structured tables
        elif isinstance(item, Table):

            table_count += 1
            rows = []

            for row_number, row in enumerate(
                item.rows, start=1
            ):

                cells = [
                    cell.text.strip()
                    for cell in row.cells
                ]

                word_count += sum(
                    len(cell.split()) for cell in cells
                )

                rows.append({
                    "row_number": row_number,
                    "grid_cols_before": row.grid_cols_before,
                    "grid_cols_after": row.grid_cols_after,
                    "cells": cells
                })

            blocks.append({
                "position": position,
                "type": "table",
                "table_number": table_count,
                "rows": rows
            })

    output = {
        "source": file.name,
        "paragraph_count": paragraph_count,
        "table_count": table_count,
        "word_count": word_count,
        "extraction_status": "INITIAL_TEXT_TABLE_EXTRACTION",
        "blocks": blocks
    }

    output_file = (
        OUTPUT_DIR / f"{file.stem}_extracted.json"
    )

    output_file.write_text(
        json.dumps(output, indent=4, ensure_ascii=False),
        encoding="utf-8"
    )

    print("=" * 60)
    print("Document:", file.name)
    print("Non-empty paragraphs:", paragraph_count)
    print("Tables extracted:", table_count)
    print("Words extracted:", word_count)
    print("Content blocks:", len(blocks))
    print("Saved to:", output_file)

print("=" * 60)
print("Initial Word extraction completed")