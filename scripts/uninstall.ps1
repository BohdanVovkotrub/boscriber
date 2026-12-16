$ErrorActionPreference = 'Stop'
$projectRoot = (Resolve-Path (Split-Path -Parent $PSScriptRoot)).Path

Write-Host 'This removes generated project files only:'
Write-Host '  node_modules, dist, and .runtime (including local server logs).'
Write-Host 'Source files and SSL certificates/private keys will be kept.'
$confirmation = Read-Host 'Type REMOVE to continue'
if ($confirmation -cne 'REMOVE') {
    Write-Host 'Uninstall cancelled.'
    exit 0
}

try {
    & powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass -File (Join-Path $PSScriptRoot 'stop.ps1')
    if ($LASTEXITCODE -ne 0) {
        throw 'Could not safely stop the project server; generated files were kept.'
    }

    foreach ($directoryName in @('node_modules', 'dist', '.runtime')) {
        $targetPath = Join-Path $projectRoot $directoryName
        $resolvedTarget = [System.IO.Path]::GetFullPath($targetPath)
        if (-not $resolvedTarget.StartsWith($projectRoot + [System.IO.Path]::DirectorySeparatorChar, [System.StringComparison]::OrdinalIgnoreCase)) {
            throw "Refusing to remove a path outside the project: $resolvedTarget"
        }
        if (Test-Path -LiteralPath $resolvedTarget) {
            Remove-Item -LiteralPath $resolvedTarget -Recurse -Force
            Write-Host "Removed $directoryName."
        }
    }

    Write-Host 'Generated project files removed. Run install.bat to install dependencies again.'
}
catch {
    Write-Error $_
    exit 1
}
