$ErrorActionPreference = 'Stop'
$projectRoot = (Resolve-Path (Split-Path -Parent $PSScriptRoot)).Path
$runtimeDirectory = Join-Path $projectRoot '.runtime'
$statePath = Join-Path $runtimeDirectory 'server-process.json'
$serverEntry = Join-Path $projectRoot 'server\index.mjs'
$configPath = Join-Path $projectRoot 'config\server.config.json'
. (Join-Path $PSScriptRoot 'network.ps1')

try {
    $nodeCommand = Get-Command node.exe -ErrorAction Stop
    $npmCommand = Get-Command npm.cmd -ErrorAction Stop
    $config = Get-Content -LiteralPath $configPath -Raw | ConvertFrom-Json
    $keyPath = Join-Path $projectRoot $config.tls.keyPath
    $certPath = Join-Path $projectRoot $config.tls.certPath

    if (-not (Test-Path -LiteralPath $keyPath -PathType Leaf) -or -not (Test-Path -LiteralPath $certPath -PathType Leaf)) {
        throw 'TLS files are missing. Run scripts\create-local-ssl.bat first.'
    }

    if (-not (Test-Path -LiteralPath (Join-Path $projectRoot 'node_modules') -PathType Container)) {
        throw 'Dependencies are missing. Run install.bat first.'
    }

    if (Test-Path -LiteralPath $statePath -PathType Leaf) {
        $savedState = Get-Content -LiteralPath $statePath -Raw | ConvertFrom-Json
        $savedProcess = Get-CimInstance Win32_Process -Filter "ProcessId = $($savedState.ProcessId)" -ErrorAction SilentlyContinue
        if ($savedProcess -and $savedProcess.CommandLine -and $savedProcess.CommandLine.IndexOf($serverEntry, [System.StringComparison]::OrdinalIgnoreCase) -ge 0) {
            throw "Whisper Web is already running (PID $($savedState.ProcessId))."
        }
        Remove-Item -LiteralPath $statePath -Force
    }

    Push-Location $projectRoot
    try {
        Write-Host 'Building the application...'
        & $npmCommand.Source run build
        if ($LASTEXITCODE -ne 0) {
            throw "Build failed with exit code $LASTEXITCODE."
        }
    }
    finally {
        Pop-Location
    }

    New-Item -ItemType Directory -Path $runtimeDirectory -Force | Out-Null
    $stdoutPath = Join-Path $runtimeDirectory 'server.out.log'
    $stderrPath = Join-Path $runtimeDirectory 'server.err.log'
    $quotedEntry = '"' + $serverEntry + '"'
    $serverProcess = Start-Process -FilePath $nodeCommand.Source -ArgumentList $quotedEntry -WorkingDirectory $projectRoot -WindowStyle Hidden -RedirectStandardOutput $stdoutPath -RedirectStandardError $stderrPath -PassThru

    Start-Sleep -Seconds 2
    $serverProcess.Refresh()
    if ($serverProcess.HasExited) {
        $errorTail = if (Test-Path -LiteralPath $stderrPath) { (Get-Content -LiteralPath $stderrPath -Tail 20) -join [Environment]::NewLine } else { '' }
        throw "The HTTPS server exited during startup. $errorTail"
    }

    [ordered]@{
        ProcessId = $serverProcess.Id
        ScriptPath = $serverEntry
        StartedAtUtc = [DateTime]::UtcNow.ToString('o')
    } | ConvertTo-Json | Set-Content -LiteralPath $statePath -Encoding ascii

    $addresses = @('localhost')
    $lanAddress = Get-LanIPv4Address
    if (-not $lanAddress) {
        Write-Warning 'Windows did not provide LAN addresses to this process. The server will keep running; use ipconfig to find its IPv4 address.'
    }
    if ($lanAddress) { $addresses += $lanAddress }

    Write-Host "Whisper Web is running (PID $($serverProcess.Id))."
    foreach ($address in $addresses) {
        Write-Host "  https://${address}:$($config.port)/"
    }
    Write-Host "Logs: $runtimeDirectory"
}
catch {
    Write-Error $_
    exit 1
}
