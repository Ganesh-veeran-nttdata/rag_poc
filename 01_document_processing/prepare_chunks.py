from pathlib import Path
import json

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "synthetic_data"
OUTPUT_FILE = ROOT / "processed_documents" / "sop_chunks.json"

sop_files = sorted(DATA_DIR.rglob("*_sop.txt"))

if len(sop_files) != 3:
    raise ValueError("Expected exactly three synthetic SOPs")

chunks = []

for file in sop_files:

    # Read the document
    text = file.read_text(encoding="utf-8-sig")

    # Clean unnecessary whitespace
    text = "\n".join(
        line.strip() for line in text.splitlines()
    ).strip()

    # Extract document metadata
    metadata = {}

    for line in text.splitlines():
        for field in ["Document ID", "Version", "Process"]:
            if line.startswith(field + ":"):
                metadata[field] = line.split(":", 1)[1].strip()

    # Prepare one chunk per SOP
    chunk = {
        "chunk_id": metadata["Document ID"] + "_001",
        "document_id": metadata["Document ID"],
        "source": file.name,
        "version": metadata["Version"],
        "process": metadata["Process"],
        "word_count": len(text.split()),
        "text": text
    }

    chunks.append(chunk)

    print("Chunk ID:", chunk["chunk_id"])
    print("Process:", chunk["process"])
    print("Words:", chunk["word_count"])
    print("-" * 50)

# Save the prepared chunks
result = json.dumps(chunks, indent=4, ensure_ascii=False)

if OUTPUT_FILE.exists():
    if OUTPUT_FILE.read_text(encoding="utf-8") != result:
        raise FileExistsError("Existing output differs. Review first.")
else:
    OUTPUT_FILE.write_text(result, encoding="utf-8")

print("Total chunks:", len(chunks))
print("Saved to:", OUTPUT_FILE)
print("Chunk preparation completed")