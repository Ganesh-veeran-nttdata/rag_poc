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

# Select one sample image
$image = Get-ChildItem `
    -LiteralPath "F:\RAG POC\processed_documents\word_images\AGENT CHG SOP" `
    -Filter "*.png" -File |
    Sort-Object Length -Descending |
    Select-Object -First 1

if (-not $image) {
    throw "No PNG image found"
}

Write-Host "Testing image:" $image.Name

# Initialize English OCR
$language = [Windows.Globalization.Language]::new("en-US")

$engine = [Windows.Media.Ocr.OcrEngine]::TryCreateFromLanguage(
    $language
)

if (-not $engine) {
    throw "OCR engine initialization failed"
}

# Open image
$file = Await-Operation `
    ([Windows.Storage.StorageFile]::GetFileFromPathAsync($image.FullName)) `
    ([Windows.Storage.StorageFile])

$stream = Await-Operation `
    ($file.OpenAsync([Windows.Storage.FileAccessMode]::Read)) `
    ([Windows.Storage.Streams.IRandomAccessStream])

try {
    $decoder = Await-Operation `
        ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($stream)) `
        ([Windows.Graphics.Imaging.BitmapDecoder])

    $bitmap = Await-Operation `
        ($decoder.GetSoftwareBitmapAsync()) `
        ([Windows.Graphics.Imaging.SoftwareBitmap])

    try {
        Write-Host "Image width:" $bitmap.PixelWidth
        Write-Host "Image height:" $bitmap.PixelHeight

        # Recognize text
        $result = Await-Operation `
            ($engine.RecognizeAsync($bitmap)) `
            ([Windows.Media.Ocr.OcrResult])

        # Save extracted text locally
        $output = "F:\RAG POC\temp\ocr_test_result.txt"

        $result.Text | Set-Content -LiteralPath $output -Encoding UTF8

        Write-Host "Lines extracted:" $result.Lines.Count
        Write-Host "Characters extracted:" $result.Text.Length
        Write-Host "Output saved to:" $output
        Write-Host "OCR test completed"
    }
    finally {
        $bitmap.Dispose()
    }
}
finally {
    $stream.Dispose()
}