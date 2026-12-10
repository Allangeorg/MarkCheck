param(
    [Parameter(Mandatory = $true)][string]$InputPdf,
    [Parameter(Mandatory = $true)][string]$OutputPng,
    [switch]$PracticePacket
)

$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$null = [Windows.Storage.StorageFile, Windows.Storage, ContentType=WindowsRuntime]
$null = [Windows.Data.Pdf.PdfDocument, Windows.Data.Pdf, ContentType=WindowsRuntime]
$null = [Windows.Data.Pdf.PdfPageRenderOptions, Windows.Data.Pdf, ContentType=WindowsRuntime]
$null = [Windows.Storage.Streams.InMemoryRandomAccessStream, Windows.Storage.Streams, ContentType=WindowsRuntime]
$null = [Windows.Graphics.Imaging.BitmapEncoder, Windows.Graphics.Imaging, ContentType=WindowsRuntime]

$asTask = [System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {
    $_.Name -eq 'AsTask' -and $_.IsGenericMethod -and $_.GetParameters().Count -eq 1 -and
        $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1'
} | Select-Object -First 1

function Get-WinRtResult($Operation, [Type]$ResultType) {
    $task = $asTask.MakeGenericMethod($ResultType).Invoke($null, @($Operation))
    return $task.GetAwaiter().GetResult()
}

$file = Get-WinRtResult ([Windows.Storage.StorageFile]::GetFileFromPathAsync($InputPdf)) ([Windows.Storage.StorageFile])
$document = Get-WinRtResult ([Windows.Data.Pdf.PdfDocument]::LoadFromFileAsync($file)) ([Windows.Data.Pdf.PdfDocument])
if ($document.PageCount -ne 1 -and -not ($PracticePacket -and $document.PageCount -eq 2)) {
    exit 2
}

$page = $document.GetPage($document.PageCount - 1)
$memory = [Windows.Storage.Streams.InMemoryRandomAccessStream]::new()
try {
    $options = [Windows.Data.Pdf.PdfPageRenderOptions]::new()
    $options.BitmapEncoderId = [Windows.Graphics.Imaging.BitmapEncoder]::PngEncoderId
    $scale = 1800 / [Math]::Max($page.Size.Width, $page.Size.Height)
    $options.DestinationWidth = [uint32][Math]::Max(1, [Math]::Round($page.Size.Width * $scale))
    $options.DestinationHeight = [uint32][Math]::Max(1, [Math]::Round($page.Size.Height * $scale))
    $asActionTask = [System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {
        $_.Name -eq 'AsTask' -and -not $_.IsGenericMethod -and $_.GetParameters().Count -eq 1
    } | Select-Object -First 1
    $task = $asActionTask.Invoke($null, @($page.RenderToStreamAsync($memory, $options)))
    $task.GetAwaiter().GetResult()
    $stream = [System.IO.WindowsRuntimeStreamExtensions]::AsStreamForRead($memory.GetInputStreamAt(0))
    try {
        $output = [System.IO.File]::Create($OutputPng)
        try { $stream.CopyTo($output) }
        finally { $output.Dispose() }
    }
    finally { $stream.Dispose() }
}
finally {
    $memory.Dispose()
    $page.Dispose()
}
