$ErrorActionPreference = 'Stop'
$projectRoot = (Resolve-Path (Split-Path -Parent $PSScriptRoot)).Path
$runtimeDirectory = Join-Path $projectRoot '.runtime'
$statePath = Join-Path $runtimeDirectory 'server-process.json'

try {
    if (-not (Test-Path -LiteralPath $statePath -PathType Leaf)) {
        Write-Host 'Whisper Web is not running (no process state found).'
        exit 0
    }

    $savedState = Get-Content -LiteralPath $statePath -Raw | ConvertFrom-Json
    $processInfo = Get-CimInstance Win32_Process -Filter "ProcessId = $($savedState.ProcessId)" -ErrorAction SilentlyContinue

    if (-not $processInfo) {
        Remove-Item -LiteralPath $statePath -Force
        Write-Host 'Removed stale process state; Whisper Web was not running.'
        exit 0
    }

    if (-not $processInfo.CommandLine -or $processInfo.CommandLine.IndexOf([string]$savedState.ScriptPath, [System.StringComparison]::OrdinalIgnoreCase) -lt 0) {
        throw "PID $($savedState.ProcessId) does not match this project's server. Refusing to stop it."
    }

    Stop-Process -Id ([int]$savedState.ProcessId) -Force
    Wait-Process -Id ([int]$savedState.ProcessId) -Timeout 10 -ErrorAction SilentlyContinue
    Remove-Item -LiteralPath $statePath -Force
    Write-Host 'Whisper Web stopped.'
}
catch {
    Write-Error $_
    exit 1
}
