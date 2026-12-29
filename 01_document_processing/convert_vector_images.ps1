$ErrorActionPreference = "Stop"

Add-Type -AssemblyName System.Drawing

$root = Split-Path -Parent $PSScriptRoot

$inputRoot = Join-Path $root "processed_documents\word_images"
$outputRoot = Join-Path $root "processed_documents\converted_images"

New-Item -ItemType Directory -Path $outputRoot -Force | Out-Null

$files = @(Get-ChildItem -Path $inputRoot -Recurse -File |
    Where-Object {
        $_.Extension -in @(".wmf", ".emf")
    })

$results = @()

foreach ($file in $files) {

    $image = $null
    $bitmap = $null
    $graphics = $null

    $record = [ordered]@{
        source_file = $file.FullName
        converted_file = ""
        status = "PENDING"
        error = ""
    }

    try {

        $relativeFolder = $file.DirectoryName.Substring(
            $inputRoot.Length
        ).TrimStart('\')

        $destination = Join-Path $outputRoot $relativeFolder

        New-Item -ItemType Directory `
            -Path $destination -Force | Out-Null

        $outputFile = Join-Path $destination (
            $file.BaseName + "_" +
            $file.Extension.TrimStart('.') + ".png"
        )

        $image = [System.Drawing.Image]::FromFile(
            $file.FullName
        )

        if ($image.Width -le 0 -or $image.Height -le 0) {
            throw "Invalid image dimensions"
        }

        $scale = [Math]::Min(
            2.0,
            2400.0 / [Math]::Max(
                $image.Width, $image.Height
            )
        )

        $width = [Math]::Max(
            1, [int]($image.Width * $scale)
        )

        $height = [Math]::Max(
            1, [int]($image.Height * $scale)
        )

        $bitmap = New-Object System.Drawing.Bitmap(
            $width, $height
        )

        $graphics = [System.Drawing.Graphics]::FromImage(
            $bitmap
        )

        $graphics.Clear(
            [System.Drawing.Color]::White
        )

        $graphics.DrawImage(
            $image, 0, 0, $width, $height
        )

        $bitmap.Save(
            $outputFile,
            [System.Drawing.Imaging.ImageFormat]::Png
        )

        $record.converted_file = $outputFile
        $record.status = "CONVERTED"

        Write-Host "SUCCESS: $($file.Name)" -ForegroundColor Green

    }
    catch {

        $record.status = "FAILED"
        $record.error = $_.Exception.Message

        Write-Host "FAILED: $($file.Name)" -ForegroundColor Red

    }
    finally {

        if ($graphics) { $graphics.Dispose() }
        if ($bitmap) { $bitmap.Dispose() }
        if ($image) { $image.Dispose() }

    }

    $results += [PSCustomObject]$record
}

$reportPath = Join-Path $outputRoot "conversion_report.json"

ConvertTo-Json -InputObject @($results) -Depth 5 |
    Set-Content -Path $reportPath -Encoding UTF8

Write-Host ""
Write-Host "========== CONVERSION SUMMARY =========="

Write-Host "Total vector images: $($files.Count)"

Write-Host "Converted: $(@($results | Where-Object {
    $_.status -eq 'CONVERTED'
}).Count)"

Write-Host "Failed: $(@($results | Where-Object {
    $_.status -eq 'FAILED'
}).Count)"

Write-Host "Report saved: $reportPath"