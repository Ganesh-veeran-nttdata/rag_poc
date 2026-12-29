$ErrorActionPreference = "Stop"

Add-Type -AssemblyName System.Runtime.WindowsRuntime

$null = [Windows.Storage.StorageFile, Windows.Storage, ContentType=WindowsRuntime]
$null = [Windows.Storage.Streams.IRandomAccessStream, Windows.Storage.Streams, ContentType=WindowsRuntime]
$null = [Windows.Graphics.Imaging.BitmapDecoder, Windows.Graphics.Imaging, ContentType=WindowsRuntime]
$null = [Windows.Graphics.Imaging.SoftwareBitmap, Windows.Graphics.Imaging, ContentType=WindowsRuntime]
$null = [Windows.Media.Ocr.OcrEngine, Windows.Foundation, ContentType=WindowsRuntime]
$null = [Windows.Media.Ocr.OcrResult, Windows.Foundation, ContentType=WindowsRuntime]
$null = [Windows.Globalization.Language, Windows.Globalization, ContentType=WindowsRuntime]

function Await-Operation($operation, $resultType) {

    $method = [System.WindowsRuntimeSystemExtensions].GetMethods() |
        Where-Object {
            $_.Name -eq "AsTask" -and
            $_.IsGenericMethodDefinition -and
            $_.GetParameters().Count -eq 1 -and
            $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1'
        } | Select-Object -First 1

    $task = $method.MakeGenericMethod($resultType).Invoke(
        $null, @($operation)
    )

    $task.Wait()

    return $task.Result
}

$root = Split-Path -Parent $PSScriptRoot

$reportPath = Join-Path $root `
    "processed_documents\converted_images\conversion_report.json"

$outputRoot = Join-Path $root `
    "processed_documents\image_ocr"

New-Item -ItemType Directory `
    -Path $outputRoot -Force | Out-Null

$conversionRecords = Get-Content $reportPath -Raw |
    ConvertFrom-Json

Write-Host "Conversion records loaded: $($conversionRecords.Count)"

$language = New-Object Windows.Globalization.Language "en-US"

$engine = [Windows.Media.Ocr.OcrEngine]::TryCreateFromLanguage(
    $language
)

if ($null -eq $engine) {
    throw "English OCR engine is unavailable."
}

$results = @()

foreach ($item in $conversionRecords) {

    $stream = $null
    $bitmap = $null

    $record = [ordered]@{
        source_document = ""
        image_id = ""
        original_image = $item.source_file
        converted_image = $item.converted_file
        document_positions = @()
        status = "PENDING"
        text = ""
        lines = @()
        line_count = 0
        character_count = 0
        error = ""
    }

    try {

        $originalFolder = Split-Path $item.source_file -Parent
        $originalName = Split-Path $item.source_file -Leaf

        $manifestPath = Join-Path $originalFolder "image_manifest.json"

        $manifest = Get-Content $manifestPath -Raw |
            ConvertFrom-Json

        $matched = $manifest | Where-Object {
            (Split-Path $_.image_file -Leaf) -eq $originalName
        } | Select-Object -First 1

        if ($null -eq $matched) {
            throw "Original image metadata not found."
        }

        $record.source_document = $matched.source_document
        $record.image_id = $matched.image_id
        $record.document_positions = @(
            $matched.document_positions
        )

        if ($item.status -ne "CONVERTED") {
            throw "Image conversion was unsuccessful."
        }

        $file = Await-Operation `
            ([Windows.Storage.StorageFile]::GetFileFromPathAsync(
                $item.converted_file
            )) `
            ([Windows.Storage.StorageFile])

        $stream = Await-Operation `
            ($file.OpenAsync(
                [Windows.Storage.FileAccessMode]::Read
            )) `
            ([Windows.Storage.Streams.IRandomAccessStream])

        $decoder = Await-Operation `
            ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync(
                $stream
            )) `
            ([Windows.Graphics.Imaging.BitmapDecoder])

        $maxDimension = [Windows.Media.Ocr.OcrEngine]::MaxImageDimension

        if (
            $decoder.PixelWidth -gt $maxDimension -or
            $decoder.PixelHeight -gt $maxDimension
        ) {
            throw "Image exceeds OCR dimension limit."
        }

        $bitmap = Await-Operation `
            ($decoder.GetSoftwareBitmapAsync()) `
            ([Windows.Graphics.Imaging.SoftwareBitmap])

        $result = Await-Operation `
            ($engine.RecognizeAsync($bitmap)) `
            ([Windows.Media.Ocr.OcrResult])

        $record.text = [string]$result.Text

        $lineRecords = @()

        foreach ($line in $result.Lines) {

            $words = @()

            foreach ($word in $line.Words) {

                $rect = $word.BoundingRect

                $words += [PSCustomObject]@{
                    text = $word.Text
                    x = $rect.X
                    y = $rect.Y
                    width = $rect.Width
                    height = $rect.Height
                }
            }

            $lineRecords += [PSCustomObject]@{
                text = $line.Text
                words = $words
            }
        }

        $record.lines = $lineRecords
        $record.line_count = $lineRecords.Count
        $record.character_count = $record.text.Length

        if ([string]::IsNullOrWhiteSpace($record.text)) {
            $record.status = "NO_TEXT_DETECTED"
        }
        else {
            $record.status = "OCR_COMPLETED"
        }

        Write-Host "$originalName : $($record.status)"

    }
    catch {

        $record.status = "OCR_FAILED"
        $record.error = $_.Exception.Message

        Write-Host "FAILED: $($item.source_file)" `
            -ForegroundColor Red

    }
    finally {

        if ($bitmap) { $bitmap.Dispose() }
        if ($stream) { $stream.Dispose() }

    }

    $results += [PSCustomObject]$record
}

$outputPath = Join-Path $outputRoot `
    "converted_ocr_results.json"

ConvertTo-Json -InputObject @($results) -Depth 10 |
    Set-Content -Path $outputPath -Encoding UTF8

Write-Host ""
Write-Host "========== OCR SUMMARY =========="
Write-Host "Total images: $($results.Count)"

Write-Host "OCR completed: $(@($results | Where-Object {
    $_.status -eq 'OCR_COMPLETED'
}).Count)"

Write-Host "No text detected: $(@($results | Where-Object {
    $_.status -eq 'NO_TEXT_DETECTED'
}).Count)"

Write-Host "Failed: $(@($results | Where-Object {
    $_.status -eq 'OCR_FAILED'
}).Count)"

Write-Host "Results saved: $outputPath"