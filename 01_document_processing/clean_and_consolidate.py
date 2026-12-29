import json
import re
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "processed_documents"
OUTPUT = BASE / "cleaned_documents"
OUTPUT.mkdir(exist_ok=True)


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def clean_text(text):
    text = unicodedata.normalize("NFC", text or "")
    text = text.replace("\xa0", " ")
    text = text.replace("\u200b", "")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def clean_cells(value):
    if isinstance(value, str):
        return clean_text(value)
    if isinstance(value, list):
        return [clean_cells(v) for v in value]
    if isinstance(value, dict):
        return {k: clean_cells(v) for k, v in value.items()}
    return value


original = load_json(BASE / "image_ocr" / "ocr_results.json")
converted = load_json(BASE / "image_ocr" / "converted_ocr_results.json")

images = {}

for item in original + converted:
    key = (Path(item["source_document"]).name, item["image_id"])
    if key not in images or item["status"] == "OCR_COMPLETED":
        images[key] = item


for file in sorted((BASE / "word_extraction").glob("*.json")):

    doc = load_json(file)
    source = Path(doc["source"]).name

    blocks = []
    review = []

    for block in doc["blocks"]:
        block = block.copy()

        if block["type"] == "paragraph":
            block["text"] = clean_text(block["text"])
            if not block["text"]:
                continue

        elif block["type"] == "table":
            block["rows"] = clean_cells(block["rows"])

        blocks.append(block)

    for (name, image_id), image in images.items():

        if name != source:
            continue

        positions = image.get("document_positions") or []
        text = clean_text(image.get("text"))

        if not positions or not text:
            review.append({
                "image_id": image_id,
                "status": image["status"],
                "positions": positions,
                "text": text
            })
            continue

        for position in sorted(set(positions)):
            blocks.append({
                "position": position,
                "type": "image_ocr",
                "image_id": image_id,
                "text": text,
                "requires_validation": True
            })

    blocks.sort(key=lambda b: b["position"])

    result = {
        "source": source,
        "blocks": blocks,
        "review_images": review
    }

    destination = OUTPUT / f"{Path(source).stem}_cleaned.json"

    destination.write_text(
        json.dumps(result, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )

    print("=" * 45)
    print("Document:", source)

    for kind in ["paragraph", "table", "image_ocr"]:
        print(kind, sum(b["type"] == kind for b in blocks))

    print("Images requiring separate review:", len(review))
    print("Total blocks:", len(blocks))

print("\nCleaning and consolidation completed")