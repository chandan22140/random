<#
.SYNOPSIS
Persistent Windows PowerShell 5.1 OCR bridge using native Windows.Media.Ocr.

.DESCRIPTION
Reads single-line JSON commands from stdin and writes single-line JSON responses
to stdout using UTF-8 (no BOM). Reuses one OcrEngine instance across all pages
to avoid repeated PowerShell process startup overhead.

No OCR text is ever written to disk or logged by this script; extracted line
text is returned only over the anonymous stdout pipe to the parent process.

Protocol:
  Startup -> {"ok":true,"event":"ready","engine_lang":"en-US","max_dim":10000,"ps_version":"..."}
  Input   -> {"cmd":"ocr","id":"1","path":"C:\\...\\page.png","timeout_ms":20000}
  Output  -> {"ok":true,"id":"1","lang":"en-US","line_count":5,"text":"..."}
          -> {"ok":false,"id":"1","error_type":"TimeoutException","error_code":"timeout"}
  Input   -> {"cmd":"ping"} -> {"ok":true,"event":"pong"}
  Input   -> {"cmd":"quit"} -> {"ok":true,"event":"bye"}
#>
[CmdletBinding()]
param(
    [string] $PreferredLang = ''
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'

$utf8NoBom = New-Object System.Text.UTF8Encoding($false)
[Console]::InputEncoding = $utf8NoBom
[Console]::OutputEncoding = $utf8NoBom

function Send-JsonFrame {
    param([Parameter(Mandatory = $true)] $Payload)
    $json = $Payload | ConvertTo-Json -Compress -Depth 4
    [Console]::Out.WriteLine($json)
    [Console]::Out.Flush()
}

function Get-SafeErrorType {
    param($Err)
    try {
        $base = if ($Err -is [System.Exception]) { $Err.GetBaseException() } else { $Err.Exception.GetBaseException() }
        $raw = $base.GetType().Name
        $clean = ($raw -replace '[^A-Za-z0-9_.]', '')
        if ([string]::IsNullOrEmpty($clean)) { return 'Exception' }
        if ($clean.Length -gt 48) { return $clean.Substring(0, 48) }
        return $clean
    } catch {
        return 'Exception'
    }
}

try {
    Add-Type -AssemblyName System.Runtime.WindowsRuntime

    $null = [Windows.Storage.StorageFile, Windows.Storage, ContentType=WindowsRuntime]
    $null = [Windows.Storage.FileAccessMode, Windows.Storage, ContentType=WindowsRuntime]
    $null = [Windows.Storage.Streams.IRandomAccessStream, Windows.Storage.Streams, ContentType=WindowsRuntime]
    $null = [Windows.Graphics.Imaging.BitmapDecoder, Windows.Graphics.Imaging, ContentType=WindowsRuntime]
    $null = [Windows.Graphics.Imaging.SoftwareBitmap, Windows.Graphics.Imaging, ContentType=WindowsRuntime]
    $null = [Windows.Graphics.Imaging.BitmapPixelFormat, Windows.Graphics.Imaging, ContentType=WindowsRuntime]
    $null = [Windows.Graphics.Imaging.BitmapAlphaMode, Windows.Graphics.Imaging, ContentType=WindowsRuntime]
    $null = [Windows.Media.Ocr.OcrEngine, Windows.Media.Ocr, ContentType=WindowsRuntime]
    $null = [Windows.Media.Ocr.OcrResult, Windows.Media.Ocr, ContentType=WindowsRuntime]
    $null = [Windows.Globalization.Language, Windows.Globalization, ContentType=WindowsRuntime]

    # Select exact generic System.WindowsRuntimeSystemExtensions.AsTask<TResult>
    # overloads for Windows.Foundation.IAsyncOperation<TResult> (distinct from
    # IAsyncActionWithProgress<TProgress> and IAsyncOperationWithProgress<T,P>).
    $opMethods = @(
        [System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {
            $_.Name -eq 'AsTask' -and
            $_.IsGenericMethodDefinition -and
            $_.GetGenericArguments().Count -eq 1 -and
            $_.GetParameters().Count -ge 1 -and
            $_.GetParameters()[0].ParameterType.IsGenericType -and
            $_.GetParameters()[0].ParameterType.GetGenericTypeDefinition().FullName -eq 'Windows.Foundation.IAsyncOperation`1'
        }
    )

    $script:AsTaskOp1 = $opMethods |
        Where-Object { $_.GetParameters().Count -eq 1 } |
        Select-Object -First 1

    $script:AsTaskOp2 = $opMethods |
        Where-Object {
            $_.GetParameters().Count -eq 2 -and
            $_.GetParameters()[1].ParameterType -eq [System.Threading.CancellationToken]
        } |
        Select-Object -First 1

    if ($null -eq $script:AsTaskOp1 -and $null -eq $script:AsTaskOp2) {
        throw (New-Object System.MissingMethodException('AsTask<TResult>(IAsyncOperation<TResult>) not found'))
    }
} catch {
    Send-JsonFrame ([ordered]@{
        ok         = $false
        event      = 'init_error'
        error_type = (Get-SafeErrorType $_)
        error_code = 'winrt_init_failed'
    })
    exit 2
}

function Invoke-WinRtAsync {
    param(
        [Parameter(Mandatory = $true)] $WinRtOp,
        [Parameter(Mandatory = $true)] [Type] $ResultType,
        [int] $TimeoutMs = 20000
    )
    if ($TimeoutMs -lt 500) { $TimeoutMs = 500 }

    $opObj = if ($WinRtOp -is [System.Management.Automation.PSObject]) { $WinRtOp.BaseObject } else { $WinRtOp }
    $cts = $null
    try {
        if ($null -ne $script:AsTaskOp2) {
            $cts = New-Object System.Threading.CancellationTokenSource
            $cts.CancelAfter($TimeoutMs + 250)
            [System.Threading.CancellationToken] $ct = $cts.Token
            $generic = $script:AsTaskOp2.MakeGenericMethod([Type[]]@($ResultType))
            $netTask = $generic.Invoke($null, [object[]]@($opObj, $ct))
        } else {
            $generic = $script:AsTaskOp1.MakeGenericMethod([Type[]]@($ResultType))
            $netTask = $generic.Invoke($null, [object[]]@($opObj))
        }

        if (-not $netTask.Wait($TimeoutMs)) {
            if ($null -ne $cts) {
                try { $cts.Cancel() } catch {}
            }
            throw (New-Object System.TimeoutException('WinRT OCR operation timed out'))
        }
        return $netTask.Result
    } finally {
        if ($null -ne $cts) {
            try { $cts.Dispose() } catch {}
        }
    }
}

$langCandidates = New-Object System.Collections.Generic.List[string]
if (-not [string]::IsNullOrWhiteSpace($PreferredLang)) {
    $langCandidates.Add($PreferredLang.Trim())
}
foreach ($fallbackTag in @('en-US', 'en-GB')) {
    if (-not $langCandidates.Contains($fallbackTag)) {
        $langCandidates.Add($fallbackTag)
    }
}

$script:OcrEngine = $null
$script:EngineLang = ''
foreach ($tag in $langCandidates) {
    try {
        $lang = New-Object Windows.Globalization.Language($tag)
        if ([Windows.Media.Ocr.OcrEngine]::IsLanguageSupported($lang)) {
            $candidate = [Windows.Media.Ocr.OcrEngine]::TryCreateFromLanguage($lang)
            if ($null -ne $candidate) {
                $script:OcrEngine = $candidate
                $script:EngineLang = [string] $candidate.RecognizerLanguage.LanguageTag
                break
            }
        }
    } catch {}
}

if ($null -eq $script:OcrEngine) {
    try {
        $candidate = [Windows.Media.Ocr.OcrEngine]::TryCreateFromUserProfileLanguages()
        if ($null -ne $candidate) {
            $script:OcrEngine = $candidate
            $script:EngineLang = [string] $candidate.RecognizerLanguage.LanguageTag
        }
    } catch {}
}

if ($null -eq $script:OcrEngine) {
    Send-JsonFrame ([ordered]@{
        ok         = $false
        event      = 'init_error'
        error_type = 'OcrEngineUnavailable'
        error_code = 'no_supported_ocr_language'
    })
    exit 2
}

$maxDim = 4096
try {
    $maxDim = [int] [Windows.Media.Ocr.OcrEngine]::MaxImageDimension
} catch {}

Send-JsonFrame ([ordered]@{
    ok          = $true
    event       = 'ready'
    engine_lang = $script:EngineLang
    max_dim     = $maxDim
    ps_version  = [string] $PSVersionTable.PSVersion
})

$maxTextChars = 131072

while ($true) {
    $rawLine = [Console]::In.ReadLine()
    if ($null -eq $rawLine) {
        break
    }
    if ([string]::IsNullOrWhiteSpace($rawLine)) {
        continue
    }

    $req = $null
    try {
        $req = $rawLine | ConvertFrom-Json
    } catch {
        Send-JsonFrame ([ordered]@{
            ok         = $false
            id         = ''
            error_type = (Get-SafeErrorType $_)
            error_code = 'invalid_json'
        })
        continue
    }

    $cmd = ''
    if ($null -ne $req.PSObject.Properties['cmd']) { $cmd = [string] $req.cmd }
    $reqId = ''
    if ($null -ne $req.PSObject.Properties['id']) { $reqId = [string] $req.id }

    if ($cmd -eq 'quit') {
        Send-JsonFrame ([ordered]@{
            ok    = $true
            id    = $reqId
            event = 'bye'
        })
        break
    }

    if ($cmd -eq 'ping') {
        Send-JsonFrame ([ordered]@{
            ok    = $true
            id    = $reqId
            event = 'pong'
        })
        continue
    }

    if ($cmd -ne 'ocr') {
        Send-JsonFrame ([ordered]@{
            ok         = $false
            id         = $reqId
            error_type = 'InvalidCommand'
            error_code = 'unknown_cmd'
        })
        continue
    }

    $imgPath = ''
    if ($null -ne $req.PSObject.Properties['path']) { $imgPath = [string] $req.path }
    $timeoutMs = 20000
    if ($null -ne $req.PSObject.Properties['timeout_ms']) {
        try { $timeoutMs = [int] $req.timeout_ms } catch { $timeoutMs = 20000 }
    }
    if ($timeoutMs -lt 1000) { $timeoutMs = 1000 }
    if ($timeoutMs -gt 120000) { $timeoutMs = 120000 }

    if ([string]::IsNullOrWhiteSpace($imgPath)) {
        Send-JsonFrame ([ordered]@{
            ok         = $false
            id         = $reqId
            error_type = 'ArgumentException'
            error_code = 'missing_path'
        })
        continue
    }

    $stream = $null
    $bitmap = $null
    try {
        $fullPath = [System.IO.Path]::GetFullPath($imgPath)
        if (-not [System.IO.File]::Exists($fullPath)) {
            Send-JsonFrame ([ordered]@{
                ok         = $false
                id         = $reqId
                error_type = 'FileNotFoundException'
                error_code = 'missing_image'
            })
            continue
        }

        $stopwatch = [System.Diagnostics.Stopwatch]::StartNew()
        $remainingMs = {
            $left = $timeoutMs - [int] $stopwatch.ElapsedMilliseconds
            if ($left -lt 500) { return 500 }
            return $left
        }

        $file = Invoke-WinRtAsync `
            -WinRtOp ([Windows.Storage.StorageFile]::GetFileFromPathAsync($fullPath)) `
            -ResultType ([Windows.Storage.StorageFile]) `
            -TimeoutMs (& $remainingMs)

        $stream = Invoke-WinRtAsync `
            -WinRtOp ($file.OpenAsync([Windows.Storage.FileAccessMode]::Read)) `
            -ResultType ([Windows.Storage.Streams.IRandomAccessStream]) `
            -TimeoutMs (& $remainingMs)

        $decoder = Invoke-WinRtAsync `
            -WinRtOp ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($stream)) `
            -ResultType ([Windows.Graphics.Imaging.BitmapDecoder]) `
            -TimeoutMs (& $remainingMs)

        $bitmap = Invoke-WinRtAsync `
            -WinRtOp ($decoder.GetSoftwareBitmapAsync()) `
            -ResultType ([Windows.Graphics.Imaging.SoftwareBitmap]) `
            -TimeoutMs (& $remainingMs)

        if ($bitmap.BitmapPixelFormat -ne [Windows.Graphics.Imaging.BitmapPixelFormat]::Bgra8 -or
            $bitmap.BitmapAlphaMode -eq [Windows.Graphics.Imaging.BitmapAlphaMode]::Straight) {
            $converted = [Windows.Graphics.Imaging.SoftwareBitmap]::Convert(
                $bitmap,
                [Windows.Graphics.Imaging.BitmapPixelFormat]::Bgra8,
                [Windows.Graphics.Imaging.BitmapAlphaMode]::Premultiplied
            )
            try { $bitmap.Dispose() } catch {}
            $bitmap = $converted
        }

        $ocrResult = Invoke-WinRtAsync `
            -WinRtOp ($script:OcrEngine.RecognizeAsync($bitmap)) `
            -ResultType ([Windows.Media.Ocr.OcrResult]) `
            -TimeoutMs (& $remainingMs)

        $lines = New-Object System.Collections.Generic.List[string]
        if ($null -ne $ocrResult -and $null -ne $ocrResult.Lines) {
            foreach ($ocrLine in $ocrResult.Lines) {
                if ($null -ne $ocrLine -and $null -ne $ocrLine.Text -and $ocrLine.Text.Length -gt 0) {
                    $lines.Add([string] $ocrLine.Text)
                }
            }
        }
        $ocrText = $lines -join "`n"
        if ($ocrText.Length -gt $maxTextChars) {
            $ocrText = $ocrText.Substring(0, $maxTextChars)
        }

        Send-JsonFrame ([ordered]@{
            ok         = $true
            id         = $reqId
            lang       = $script:EngineLang
            line_count = $lines.Count
            text       = $ocrText
        })
        $ocrText = $null
        $ocrResult = $null
        $lines = $null
    } catch {
        $errType = Get-SafeErrorType $_
        $errCode = if ($errType -match 'Timeout') { 'timeout' } else { 'winrt_ocr_failed' }
        Send-JsonFrame ([ordered]@{
            ok         = $false
            id         = $reqId
            error_type = $errType
            error_code = $errCode
        })
    } finally {
        if ($null -ne $bitmap) {
            try { $bitmap.Dispose() } catch {}
            $bitmap = $null
        }
        if ($null -ne $stream) {
            try { $stream.Dispose() } catch {}
            $stream = $null
        }
    }
}

exit 0
