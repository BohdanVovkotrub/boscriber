$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot

try {
    $nodeCommand = Get-Command node.exe -ErrorAction Stop
    $npmCommand = Get-Command npm.cmd -ErrorAction Stop
    $nodeVersionText = (& $nodeCommand.Source --version).TrimStart('v')
    $nodeVersion = [version]$nodeVersionText

    if ($nodeVersion -lt [version]'22.12.0') {
        throw "Node.js 22.12.0 or newer is required. Found $nodeVersionText."
    }

    Write-Host "Using Node.js $nodeVersionText. Installing locked dependencies..."
    Push-Location $projectRoot
    try {
        & $npmCommand.Source ci
        if ($LASTEXITCODE -ne 0) {
            throw "npm ci failed with exit code $LASTEXITCODE."
        }
    }
    finally {
        Pop-Location
    }

    Write-Host 'Installation completed.'

    $yesPattern = '^(y|yes|\u0442\u0430\u043a(?:,\s*.*)?)$'
    $noPattern = '^(n|no|\u043d\u0456|\u043d\u0435)$'
    do {
        $certificateAnswer = (Read-Host 'Create local TLS certificates now? (yes/no; tak, stvoryty is also accepted)').Trim()
    } while ($certificateAnswer -notmatch $yesPattern -and $certificateAnswer -notmatch $noPattern)

    if ($certificateAnswer -match $yesPattern) {
        $certificateScript = Join-Path $PSScriptRoot 'create-local-ssl.bat'
        if (-not (Test-Path -LiteralPath $certificateScript -PathType Leaf)) {
            throw 'Certificate generator scripts/create-local-ssl.bat was not found.'
        }

        Write-Host 'Starting the interactive certificate generator...'
        & $env:ComSpec /d /c ('"' + $certificateScript + '"')
        if ($LASTEXITCODE -ne 0) {
            throw "Certificate generation failed with exit code $LASTEXITCODE."
        }

        do {
            $exposeAnswer = (Read-Host 'Allow LAN devices to download public rootCA.crt from /certs/rootCA.crt? Keep no for public hosting. (yes/no)').Trim()
        } while ($exposeAnswer -notmatch $yesPattern -and $exposeAnswer -notmatch $noPattern)

        $localServerConfigPath = Join-Path $projectRoot 'config\server.local.config.json'
        $exposeCaCert = [bool]($exposeAnswer -match $yesPattern)
        [ordered]@{
            tls = [ordered]@{
                exposeCaCert = $exposeCaCert
            }
        } | ConvertTo-Json -Depth 3 | Set-Content -LiteralPath $localServerConfigPath -Encoding utf8
        if ($exposeCaCert) {
            Write-Host 'Saved local LAN override in config\server.local.config.json (exposeCaCert=true; gitignored).'
        }
        else {
            Write-Host 'Saved local override in config\server.local.config.json (exposeCaCert=false).'
        }
    }
    else {
        Write-Host 'Certificate generation skipped. You can run scripts\create-local-ssl.bat later.'
    }
}
catch {
    Write-Error $_
    exit 1
}
