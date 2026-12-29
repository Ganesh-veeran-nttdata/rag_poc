import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import zipfile

from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4


ROOT = Path(__file__).resolve().parents[1]

STEPS = [
    ("01_document_processing", "extract_word_documents.py"),
    ("01_document_processing", "extract_word_images.py"),
    ("01_document_processing", "convert_vector_images.ps1"),
    ("01_document_processing", "extract_image_text.ps1"),
    ("01_document_processing", "extract_converted_image_text.ps1"),
    ("01_document_processing", "clean_and_consolidate.py"),
    ("01_document_processing", "prepare_word_chunks.py"),
    ("02_embedding_and_ingestion", "ingest_word_sops.py"),
]

MAX_FILE_SIZE = 50 * 1024 * 1024
MAX_EXPANDED_SIZE = 500 * 1024 * 1024
MAX_DOCUMENTS = 100


def write_json(path, data):

    path.parent.mkdir(parents=True, exist_ok=True)

    temporary = path.with_suffix(".tmp")

    temporary.write_text(
        json.dumps(data, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    os.replace(temporary, path)


def file_hash(path):

    digest = hashlib.sha256()

    with path.open("rb") as file:
        for block in iter(lambda: file.read(1048576), b""):
            digest.update(block)

    return digest.hexdigest()


def validate_docx(path):

    if path.stat().st_size > MAX_FILE_SIZE:
        raise ValueError(f"Document exceeds size limit: {path.name}")

    with zipfile.ZipFile(path) as archive:

        members = archive.infolist()

        if len(members) > 10000:
            raise ValueError("Too many document components")

        if sum(item.file_size for item in members) > MAX_EXPANDED_SIZE:
            raise ValueError("Expanded document exceeds size limit")

        for item in members:

            member = Path(item.filename)

            if member.is_absolute() or ".." in member.parts:
                raise ValueError("Unsafe document archive")

            if item.flag_bits & 1:
                raise ValueError("Encrypted document is unsupported")

        names = set(archive.namelist())

        if "word/document.xml" not in names:
            raise ValueError(f"Invalid Word document: {path.name}")


def collect_documents(input_dir, job):

    files = sorted(
        path for path in input_dir.rglob("*")
        if path.is_file()
        and path.suffix.lower() == ".docx"
        and not path.name.startswith("~$")
    )

    if not files:
        raise ValueError("No Word documents found")

    if len(files) > MAX_DOCUMENTS:
        raise ValueError("Document limit exceeded")

    manifest = []
    hashes = set()
    filenames = set()

    for path in files:

        validate_docx(path)

        digest = file_hash(path)

        if digest in hashes:
            print(f"Duplicate skipped: {path.name}")
            continue

        filename = path.name.casefold()

        if filename in filenames:
            raise ValueError(
                f"Different documents have the same filename: {path.name}"
            )

        destination = job / "synthetic_data" / path.name

        shutil.copy2(path, destination)

        if file_hash(destination) != digest:
            raise ValueError("Document copy verification failed")

        hashes.add(digest)
        filenames.add(filename)

        manifest.append({
            "filename": path.name,
            "sha256": digest,
            "size_bytes": destination.stat().st_size,
        })

    return manifest


def prepare_scripts(job):

    shared_models = ROOT / "models"

    if not shared_models.is_dir():
        raise FileNotFoundError("Shared model directory not found")

    for folder, filename in STEPS:

        source = ROOT / folder / filename
        destination = job / folder / filename

        code = source.read_text(encoding="utf-8-sig")

        destination.parent.mkdir(parents=True, exist_ok=True)

        if source.suffix == ".py":

            # Reuse shared model files without copying model weights.
            code = re.sub(
                r"""ROOT\s*/\s*["']models["']""",
                lambda _: f"Path({str(shared_models)!r})",
                code,
            )

            compile(code, str(destination), "exec")

            destination.write_text(code, encoding="utf-8")

        else:

            # Redirect PowerShell processing to this isolated job.
            code, count = re.subn(
                r"(?im)^[ \t]*\$root[ \t]*=.*$",
                "$root = Split-Path -Parent $PSScriptRoot",
                code,
            )

            if count != 1:
                raise ValueError(
                    f"Cannot safely configure root: {filename}"
                )

            destination.write_text(code, encoding="utf-8-sig")


def execute_step(job, folder, filename, env):

    script = job / folder / filename

    log_file = job / "logs" / f"{filename}.log"

    if script.suffix == ".py":
        command = [sys.executable, str(script)]
    else:
        command = [
            "powershell.exe",
            "-NoProfile",
            "-NonInteractive",
            "-File",
            str(script),
        ]

    print(f"Running: {filename}", flush=True)

    with log_file.open("wb") as log:

        completed = subprocess.run(
            command,
            cwd=job,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            timeout=1800,
            check=False,
        )

    if completed.returncode != 0:
        raise RuntimeError(
            f"Step failed: {filename}. See {log_file.name}"
        )

    print(f"Completed: {filename}", flush=True)


def run_pipeline(input_dir):

    job_id = (
        datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        + "_"
        + uuid4().hex[:8]
    )

    job = ROOT / "ingestion_jobs" / job_id

    job.mkdir(parents=True, exist_ok=False)

    for folder in [
        "synthetic_data",
        "processed_documents",
        "processed_documents/image_ocr",
        "processed_documents/converted_images",
        "vector_store",
        "logs",
        "temp",
        "cache",
    ]:
        (job / folder).mkdir(parents=True, exist_ok=True)

    manifest_path = job / "job_manifest.json"

    manifest = {
        "job_id": job_id,
        "status": "RUNNING",
        "documents": [],
        "completed_steps": [],
    }

    write_json(manifest_path, manifest)

    env = os.environ.copy()

    env.update({
        "HF_HUB_OFFLINE": "1",
        "HF_HUB_DISABLE_TELEMETRY": "1",
        "ANONYMIZED_TELEMETRY": "False",
        "TEMP": str(job / "temp"),
        "TMP": str(job / "temp"),
        "HF_HOME": str(ROOT / "cache" / "huggingface"),
        "TORCH_HOME": str(ROOT / "cache" / "torch"),
        "PYTHONUTF8": "1",
    })

    try:

        manifest["documents"] = collect_documents(input_dir, job)

        prepare_scripts(job)

        for folder, filename in STEPS:

            processed = job / "processed_documents"

            media_dir = processed / "word_images"

            media = [
                path for path in media_dir.rglob("*")
                if path.is_file()
                and path.suffix.lower() in {
                    ".png", ".jpg", ".jpeg", ".bmp",
                    ".gif", ".tif", ".tiff", ".emf", ".wmf"
                }
            ]

            vector_media = [
                path for path in media
                if path.suffix.lower() in {".emf", ".wmf"}
            ]

            if filename == "convert_vector_images.ps1" and not vector_media:

                write_json(
                    processed / "converted_images/conversion_report.json",
                    [],
                )

            elif filename == "extract_image_text.ps1" and not media:

                write_json(
                    processed / "image_ocr/ocr_results.json",
                    [],
                )

            elif filename == "extract_converted_image_text.ps1" and not vector_media:

                write_json(
                    processed / "image_ocr/converted_ocr_results.json",
                    [],
                )

            else:
                execute_step(job, folder, filename, env)

            manifest["completed_steps"].append(filename)
            write_json(manifest_path, manifest)

        chunks = json.loads(
            (job / "processed_documents/word_chunks.json")
            .read_text(encoding="utf-8-sig")
        )

        config = json.loads(
            (job / "processed_documents/active_collection.json")
            .read_text(encoding="utf-8-sig")
        )

        ids = [chunk["chunk_id"] for chunk in chunks]

        if not chunks:
            raise ValueError("No chunks generated")

        if len(ids) != len(set(ids)):
            raise ValueError("Duplicate chunk IDs detected")

        if any(not chunk["text"].strip() for chunk in chunks):
            raise ValueError("Empty chunk detected")

        if config["records"] != len(chunks):
            raise ValueError("Indexed record count mismatch")

        manifest.update({
            "status": "COMPLETED",
            "document_count": len(manifest["documents"]),
            "chunk_count": len(chunks),
            "collection": config["collection"],
            "embedding_dimensions": config["dimensions"],
        })

        write_json(manifest_path, manifest)

        print("\n===== INGESTION SUMMARY =====")
        print("Status: COMPLETED")
        print(f"Documents: {manifest['document_count']}")
        print(f"Chunks: {manifest['chunk_count']}")
        print(f"Collection: {manifest['collection']}")
        print(f"Job location: {job}")
        print("Existing active index remains unchanged.")

    except Exception as exc:

        manifest["status"] = "FAILED"
        manifest["error_type"] = type(exc).__name__

        write_json(manifest_path, manifest)

        print(f"Ingestion failed: {exc}", file=sys.stderr)
        print(f"Job location: {job}", file=sys.stderr)

        raise SystemExit(1)


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input-dir",
        type=Path,
        required=True,
    )

    args = parser.parse_args()

    run_pipeline(args.input_dir.resolve())
