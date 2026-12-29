from pathlib import Path
from zipfile import ZipFile
from collections import Counter
import xml.etree.ElementTree as ET
import posixpath
import json

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "synthetic_data"

OUTPUT_DIR = (
    ROOT / "processed_documents" / "word_images"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"

R = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"

files = sorted(DATA_DIR.rglob("*.docx"))

for file in files:

    document_folder = OUTPUT_DIR / file.stem
    document_folder.mkdir(exist_ok=True)

    manifest = []

    with ZipFile(file) as archive:

        # Read document structure
        document_xml = ET.fromstring(
            archive.read("word/document.xml")
        )

        # Read relationships between text and images
        relationships = ET.fromstring(
            archive.read("word/_rels/document.xml.rels")
        )

        image_relationships = {}

        for rel in relationships:

            if rel.get("Type", "").endswith("/image"):

                if rel.get("TargetMode") == "External":
                    continue

                target = rel.get("Target", "")

                if target.startswith("/"):
                    media_path = target.lstrip("/")
                else:
                    media_path = posixpath.normpath(
                        posixpath.join("word", target)
                    )

                image_relationships[rel.get("Id")] = media_path

        # Identify image positions
        image_positions = {}

        body = document_xml.find(f"{W}body")

        position = 0

        for block in body:

            if block.tag not in (f"{W}p", f"{W}tbl"):
                continue

            position += 1

            for element in block.iter():

                for attribute in (
                    f"{R}embed",
                    f"{R}id"
                ):

                    rel_id = element.get(attribute)

                    if rel_id in image_relationships:

                        media_path = image_relationships[rel_id]

                        image_positions.setdefault(
                            media_path, set()
                        ).add(position)

        # Extract embedded media files
        media_files = [
            name for name in archive.namelist()
            if name.startswith("word/media/")
            and not name.endswith("/")
        ]

        for index, media_path in enumerate(
            media_files, start=1
        ):

            extension = Path(media_path).suffix.lower()

            image_name = f"image_{index:04d}{extension}"

            output_file = document_folder / image_name

            output_file.write_bytes(
                archive.read(media_path)
            )

            manifest.append({
                "image_id": f"IMG-{index:04d}",
                "source_document": file.name,
                "original_media": media_path,
                "image_file": image_name,
                "format": extension,
                "size_bytes": output_file.stat().st_size,
                "document_positions": sorted(
                    image_positions.get(media_path, set())
                ),
                "ocr_status": "PENDING"
            })

    manifest_file = document_folder / "image_manifest.json"

    manifest_file.write_text(
        json.dumps(manifest, indent=4),
        encoding="utf-8"
    )

    linked_images = sum(
        bool(item["document_positions"])
        for item in manifest
    )

    print("=" * 60)
    print("Document:", file.name)
    print("Media extracted:", len(manifest))
    print("Images linked to body:", linked_images)
    print("Images without body reference:",
          len(manifest) - linked_images)
    print("Formats:", dict(Counter(
        item["format"] for item in manifest
    )))
    print("Saved to:", document_folder)

print("=" * 60)
print("Embedded image extraction completed")