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
        } |
        Select-Object -First 1

    $task = $method.MakeGenericMethod($resultType).Invoke(
        $null, @($operation)
    )

    $task.Wait()
    return $task.Result
}
$root = Split-Path -Parent $PSScriptRoot

$imageRoot = Join-Path $root "processed_documents\word_images"
$outputRoot = Join-Path $root "processed_documents\image_ocr"

New-Item -ItemType Directory -Path $outputRoot -Force |
    Out-Null

$language = [Windows.Globalization.Language]::new("en-US")

$engine = [Windows.Media.Ocr.OcrEngine]::TryCreateFromLanguage(
    $language
)

if (-not $engine) {
    throw "OCR engine initialization failed"
}

$maxSize = [Windows.Media.Ocr.OcrEngine]::MaxImageDimension

$records = @()

foreach ($folder in (Get-ChildItem $imageRoot -Directory)) {

    Write-Host "`nProcessing document:" $folder.Name

    $manifest = Get-Content `
        -LiteralPath (Join-Path $folder.FullName "image_manifest.json") `
        -Raw | ConvertFrom-Json

    foreach ($item in $manifest) {

        $record = [ordered]@{
            source_document = $item.source_document
            image_id = $item.image_id
            image_file = $item.image_file
            document_positions = $item.document_positions
            format = $item.format
            status = "PENDING"
            text = ""
            line_count = 0
            character_count = 0
            error = ""
        }

        $stream = $null
        $bitmap = $null

        if ($item.format -notin @(".png", ".jpg", ".jpeg")) {

            $record.status = "CONVERSION_REQUIRED"

        }
        else {
            try {
                $path = Join-Path $folder.FullName $item.image_file

                $file = Await-Operation `
                    ([Windows.Storage.StorageFile]::GetFileFromPathAsync($path)) `
                    ([Windows.Storage.StorageFile])

                $stream = Await-Operation `
                    ($file.OpenAsync([Windows.Storage.FileAccessMode]::Read)) `
                    ([Windows.Storage.Streams.IRandomAccessStream])

                $decoder = Await-Operation `
                    ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($stream)) `
                    ([Windows.Graphics.Imaging.BitmapDecoder])

                if ($decoder.PixelWidth -gt $maxSize -or
                    $decoder.PixelHeight -gt $maxSize) {

                    $record.status = "RESIZE_REQUIRED"

                }
                else {
                    $bitmap = Await-Operation `
                        ($decoder.GetSoftwareBitmapAsync()) `
                        ([Windows.Graphics.Imaging.SoftwareBitmap])

                    $result = Await-Operation `
                        ($engine.RecognizeAsync($bitmap)) `
                        ([Windows.Media.Ocr.OcrResult])

                    $lines = @(
                        $result.Lines | ForEach-Object {
                            $_.Text
                        }
                    )

                    $record.text = $result.Text
                    $record.line_count = $lines.Count
                    $record.character_count = $result.Text.Length

                    if ([string]::IsNullOrWhiteSpace($result.Text)) {
                        $record.status = "NO_TEXT_DETECTED"
                    }
                    else {
                        $record.status = "OCR_COMPLETED"
                    }
                }
            }
            catch {
                $record.status = "OCR_FAILED"
                $record.error = $_.Exception.Message
            }
            finally {
                if ($bitmap) { $bitmap.Dispose() }
                if ($stream) { $stream.Dispose() }
            }
        }

        $records += [pscustomobject]$record

        Write-Host $item.image_file "|" `
            $record.status "|" `
            "Characters:" $record.character_count
    }
}

$outputFile = Join-Path $outputRoot "ocr_results.json"

ConvertTo-Json -InputObject $records -Depth 10 |
    Set-Content -LiteralPath $outputFile -Encoding UTF8

Write-Host "`n========================================"
Write-Host "OCR PROCESSING SUMMARY"
Write-Host "Total media files:" $records.Count

$records |
    Group-Object status |
    Select-Object Name, Count |
    Format-Table -AutoSize

Write-Host "Total characters extracted:" (
    ($records | Measure-Object character_count -Sum).Sum
)

Write-Host "Results saved to:" $outputFile
Write-Host "Batch OCR processing completed"