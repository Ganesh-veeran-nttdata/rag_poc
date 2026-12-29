"""Local, layout-aware Windows OCR with anchor-guided region recognition.

Run from the RAG project with the existing Python environment:
    python layout_aware_ocr.py --image PATH --anchor PF9

No index or production script is modified. OCR results may contain sensitive
document content. All intermediate files remain under the local temp folder.
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageOps, ImageEnhance

MAX_DIMENSION = 2400
MAX_ANCHORS = 6

# Use the same WinRT interface as the project's existing working OCR script.
# JSON retains the geometry that OcrResult.Text discards.
OCR_SCRIPT = r'''
param(
    [Parameter(Mandatory=$true)][string]$ImagePath,
    [Parameter(Mandatory=$true)][string]$OutputPath
)
$ErrorActionPreference = "Stop"
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$null = [Windows.Storage.StorageFile, Windows.Storage, ContentType=WindowsRuntime]
$null = [Windows.Storage.Streams.IRandomAccessStream, Windows.Storage.Streams, ContentType=WindowsRuntime]
$null = [Windows.Graphics.Imaging.BitmapDecoder, Windows.Graphics.Imaging, ContentType=WindowsRuntime]
$null = [Windows.Graphics.Imaging.SoftwareBitmap, Windows.Graphics.Imaging, ContentType=WindowsRuntime]
$null = [Windows.Media.Ocr.OcrEngine, Windows.Foundation, ContentType=WindowsRuntime]
$null = [Windows.Media.Ocr.OcrResult, Windows.Foundation, ContentType=WindowsRuntime]
$null = [Windows.Globalization.Language, Windows.Globalization, ContentType=WindowsRuntime]

$method = [System.WindowsRuntimeSystemExtensions].GetMethods() |
    Where-Object {
        $_.Name -eq "AsTask" -and
        $_.IsGenericMethodDefinition -and
        $_.GetParameters().Count -eq 1 -and
        $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1'
    } | Select-Object -First 1
if (-not $method) { throw "WinRT asynchronous adapter unavailable" }

function Await-OcrOperation($operation, $resultType) {
    $task = $method.MakeGenericMethod($resultType).Invoke($null, @($operation))
    $task.Wait()
    return $task.Result
}

$language = [Windows.Globalization.Language]::new("en-US")
$engine = [Windows.Media.Ocr.OcrEngine]::TryCreateFromLanguage($language)
if (-not $engine) { throw "English Windows OCR unavailable" }
$image = Get-Item -LiteralPath $ImagePath
$file = Await-OcrOperation ([Windows.Storage.StorageFile]::GetFileFromPathAsync($image.FullName)) ([Windows.Storage.StorageFile])
$stream = Await-OcrOperation ($file.OpenAsync([Windows.Storage.FileAccessMode]::Read)) ([Windows.Storage.Streams.IRandomAccessStream])
try {
    $decoder = Await-OcrOperation ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($stream)) ([Windows.Graphics.Imaging.BitmapDecoder])
    $bitmap = Await-OcrOperation ($decoder.GetSoftwareBitmapAsync()) ([Windows.Graphics.Imaging.SoftwareBitmap])
    try {
        $result = Await-OcrOperation ($engine.RecognizeAsync($bitmap)) ([Windows.Media.Ocr.OcrResult])
        $words = @(
            foreach ($line in $result.Lines) {
                foreach ($word in $line.Words) {
                    $r = $word.BoundingRect
                    [pscustomobject]@{
                        text = [string]$word.Text
                        x = [double]$r.X
                        y = [double]$r.Y
                        w = [double]$r.Width
                        h = [double]$r.Height
                    }
                }
            }
        )
        [pscustomobject]@{
            width = $bitmap.PixelWidth
            height = $bitmap.PixelHeight
            text = [string]$result.Text
            words = @($words)
        } | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath $OutputPath -Encoding UTF8
    } finally { $bitmap.Dispose() }
} finally { $stream.Dispose() }
'''


@dataclass(frozen=True)
class Word:
    text: str
    x: float
    y: float
    w: float
    h: float

    @property
    def cy(self):
        return self.y + self.h / 2


def token(text):
    return re.sub(r"[^A-Z0-9]", "", text.upper())


def word_rows(words):
    """Rebuild horizontal text rows from word positions, not OCR reading order."""
    rows = []
    for word in sorted(words, key=lambda w: (w.cy, w.x)):
        candidates = []
        for row in rows:
            center = statistics.median(w.cy for w in row)
            height = statistics.median(w.h for w in row)
            distance = abs(center - word.cy)
            if distance <= 0.45 * min(height, word.h):
                candidates.append((distance, row))
        if candidates:
            min(candidates, key=lambda pair: pair[0])[1].append(word)
        else:
            rows.append([word])
    return [sorted(row, key=lambda w: w.x)
            for row in sorted(rows, key=lambda r: statistics.median(w.cy for w in r))]


def find_anchors(rows, anchor):
    """Allow separately recognized pieces such as 'PF' and '9'."""
    target = token(anchor)
    for row in rows:
        for i, first in enumerate(row):
            acc = ""
            last = first
            for j in range(i, min(i + 3, len(row))):
                w = row[j]
                if j > i and w.x - (last.x + last.w) > max(first.h, w.h):
                    break
                acc += token(w.text)
                last = w
                if acc == target:
                    yield row, i, row[i:j + 1]
                    break
                if not target.startswith(acc):
                    break


def excerpt(row, i):
    # Prints the anchor and at most 65 following characters, not the whole screen.
    return " ".join(w.text for w in row[i:])[:65]


def region_for(words, width, height):
    """Use the anchor's own bounding box to isolate the terminal text row."""
    h = statistics.median(w.h for w in words)
    left = max(0, int(min(w.x for w in words) - h * 0.7))
    top = max(0, int(min(w.y for w in words) - h * 0.30))
    bottom = min(height, int(max(w.y + w.h for w in words) + h * 0.30 + 1))
    # Include the following text. Keep the crop narrow in the vertical direction.
    right = min(width, int(left + max(50 * h, 300)))
    return left, top, right, bottom


def resize_limit(image, wanted_scale=2.0):
    scale = min(wanted_scale, MAX_DIMENSION / max(image.size))
    size = tuple(max(1, round(v * scale)) for v in image.size)
    if size == image.size:
        return image.copy()
    return image.resize(size, Image.Resampling.LANCZOS)


class WindowsOCR:
    def __init__(self, workdir):
        self.workdir = workdir
        self.script = workdir / "read_ocr_geometry.ps1"
        self.script.write_text(OCR_SCRIPT, encoding="utf-8")

    def read(self, image, name):
        png = self.workdir / (name + ".png")
        output = self.workdir / (name + ".json")
        image.convert("RGB").save(png)
        p = subprocess.run(
            ["powershell.exe", "-NoProfile", "-File", str(self.script),
             "-ImagePath", str(png), "-OutputPath", str(output)],
            capture_output=True, encoding="utf-8", errors="replace",
            timeout=90,
        )
        if p.returncode != 0 or not output.is_file():
            raise RuntimeError(f"OCR failed for {name}: {p.stderr[-1000:]}")
        data = json.loads(output.read_text(encoding="utf-8-sig"))
        words = [
            Word(str(w["text"]), float(w["x"]), float(w["y"]),
                 float(w["w"]), float(w["h"]))
            for w in (data.get("words") or [])
            if w.get("text") and w.get("w", 0) > 0 and w.get("h", 0) > 0
        ]
        if not words and str(data.get("text", "")).strip():
            raise RuntimeError("OCR returned text without valid word geometry.")
        return words


def run(image_path, anchor, workdir):
    ocr = WindowsOCR(workdir)
    with Image.open(image_path) as raw:
        original = ImageOps.exif_transpose(raw).convert("RGB")
    # Full-image recognition locates the anchor. Geometry is in scaled pixels.
    scaled = resize_limit(original, wanted_scale=2.0)
    rows = word_rows(ocr.read(scaled, "full"))
    anchors = list(find_anchors(rows, anchor))
    print(f"Located {len(anchors)} occurrences of {anchor}")
    if not anchors:
        print("Anchor not detected. This image requires further OCR or manual review.")
        return False
    reports = []
    for n, (row, i, words) in enumerate(anchors[:MAX_ANCHORS], 1):
        box = region_for(words, *scaled.size)
        # Crop at original pixel resolution before upscaling to avoid resampling twice.
        sx = original.width / scaled.width
        sy = original.height / scaled.height
        source_box = (max(0, int(box[0] * sx)), max(0, int(box[1] * sy)),
                      min(original.width, int(box[2] * sx + 1)),
                      min(original.height, int(box[3] * sy + 1)))
        crop = original.crop(source_box)
        enlarged = resize_limit(crop, wanted_scale=4.0)
        contrast = ImageEnhance.Sharpness(
            ImageOps.autocontrast(enlarged.convert("L"))
        ).enhance(1.4)
        base = excerpt(row, i)
        print(f"\nAnchor {n} reconstructed row: {base}")
        result = {"source_box": source_box, "layout_row": base, "variants": {}}
        for name, region in (("row_enlarged", enlarged), ("row_contrast", contrast)):
            key = f"{name}_{n}"
            try:
                region_rows = word_rows(ocr.read(region, key))
                matches = [excerpt(r, j) for r, j, _ in find_anchors(region_rows, anchor)]
                result["variants"][name] = matches
                if matches:
                    for match in matches:
                        print(f"{name}: {match}")
                else:
                    print(f"{name}: anchor not detected")
            except (RuntimeError, subprocess.TimeoutExpired) as error:
                print(f"{name}: {error}")
                result["variants"][name] = []
        reports.append(result)
    (workdir / "anchor_report.json").write_text(
        json.dumps({"source": str(image_path), "anchor": anchor, "results": reports},
                   ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("\nOCR diagnostic complete. Compare the candidate lines with the original image.")
    print("Local report:", workdir / "anchor_report.json")
    print("No evidence has been approved or added to the vector index.")
    return True


def self_test():
    fixture = [
        Word("WRONG", 10, 2, 40, 10),
        Word("CODE", 120, 80, 25, 10),
        Word("PF", 10, 80, 12, 10),
        Word("9", 23, 80, 6, 10),
        Word("UPDT", 45, 80, 25, 10),
        Word("W/O", 75, 80, 22, 10),
        Word("SCROLLING", 140, 80, 60, 10),
        Word("ABOVE", 50, 63, 30, 10),
    ]
    rows = word_rows(fixture)
    hits = list(find_anchors(rows, "PF9"))
    assert len(hits) == 1
    row, index, anchor_words = hits[0]
    assert excerpt(row, index) == "PF 9 UPDT W/O CODE SCROLLING"
    box = region_for(anchor_words, 500, 100)
    assert box == (3, 77, 500, 94)
    assert not list(find_anchors(rows, "PF8"))
    assert resize_limit(Image.new("RGB", (4000, 2000))).size == (2400, 1200)
    print("Local layout and cropping checks passed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path)
    parser.add_argument("--anchor", default="PF9")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return 0
    if not args.image or not args.image.is_file():
        parser.error("Supply an existing extracted image with --image.")
    if not token(args.anchor):
        parser.error("Anchor must contain letters or digits.")
    base = Path(__file__).resolve().parent / "temp"
    base.mkdir(parents=True, exist_ok=True)
    workdir = Path(tempfile.mkdtemp(prefix="layout_ocr_", dir=base))
    return 0 if run(args.image.resolve(), args.anchor, workdir) else 1


if __name__ == "__main__":
    raise SystemExit(main())
