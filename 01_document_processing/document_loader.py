from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "synthetic_data"

sop_files = sorted(DATA_DIR.rglob("*_sop.txt"))

if len(sop_files) != 3:
    raise ValueError(
        f"Expected 3 SOP files, found {len(sop_files)}"
    )

print("Total SOP documents:", len(sop_files))

for file in sop_files:
    text = file.read_text(encoding="utf-8-sig")

    print("-" * 60)
    print("Document:", file.name)
    print("Characters:", len(text))
    print("Words:", len(text.split()))
    print("Content:")
    print(text)

print("Document extraction completed")