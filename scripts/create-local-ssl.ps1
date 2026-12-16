[CmdletBinding()]
param(
    [string[]] $IpAddress,
    [string[]] $DnsName = @($env:COMPUTERNAME),
    [string] $OpenSslPath
)

$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$sslDirectory = Join-Path $projectRoot 'SSL'
$opensslConfigPath = Join-Path $env:TEMP "whisper-web-openssl-$([guid]::NewGuid().ToString('N')).cnf"
$passphraseVariable = 'WHISPER_WEB_CA_PASSPHRASE'

function Resolve-OpenSsl {
    param([string] $Path)

    if ($Path) {
        if (-not (Test-Path -LiteralPath $Path -PathType Leaf)) {
            throw "Не знайдено openssl.exe за шляхом: $Path"
        }
        return (Resolve-Path -LiteralPath $Path).Path
    }

    $findInstalledOpenSsl = {
        $command = Get-Command openssl.exe -ErrorAction SilentlyContinue
        if ($command) { return $command.Source }

        $searchDirectories = @(
            (Join-Path $env:ProgramFiles 'OpenSSL\bin'),
            (Join-Path $env:ProgramFiles 'OpenSSL\4.1\bin'),
            (Join-Path $env:ProgramFiles 'OpenSSL\4.0\bin'),
            (Join-Path $env:ProgramFiles 'OpenSSL-Win64\bin'),
            (Join-Path ${env:ProgramFiles(x86)} 'OpenSSL\bin'),
            (Join-Path ${env:ProgramFiles(x86)} 'OpenSSL-Win32\bin')
        )

        $machinePath = (Get-ItemProperty -LiteralPath 'HKLM:\SYSTEM\CurrentControlSet\Control\Session Manager\Environment' -Name Path -ErrorAction SilentlyContinue).Path
        $userPath = (Get-ItemProperty -LiteralPath 'HKCU:\Environment' -Name Path -ErrorAction SilentlyContinue).Path
        $searchDirectories += @($env:Path, $machinePath, $userPath) -split ';'

        foreach ($directory in $searchDirectories | Where-Object { $_ } | Select-Object -Unique) {
            $candidate = Join-Path ([Environment]::ExpandEnvironmentVariables($directory.Trim('"'))) 'openssl.exe'
            if (Test-Path -LiteralPath $candidate -PathType Leaf) {
                return (Resolve-Path -LiteralPath $candidate).Path
            }
        }
        return $null
    }

    $installedPath = & $findInstalledOpenSsl
    if ($installedPath) { return $installedPath }

    $installerPath = Join-Path $projectRoot 'OpenSSL-x64-hybridCRT-4.1.1.exe'
    if (-not (Test-Path -LiteralPath $installerPath -PathType Leaf)) {
        throw 'OpenSSL was not found. Install OpenSSL or enter the full path to openssl.exe.'
    }

    $answer = Read-Host 'OpenSSL is not installed. Launch the downloaded OpenSSL installer now? (yes/no; tak accepted)'
    if ($answer -notmatch '^(y|yes|\u0442\u0430\u043a)$') {
        throw "OpenSSL was not installed. Run '$installerPath' manually, then rerun this script."
    }

    $signature = Get-AuthenticodeSignature -LiteralPath $installerPath
    if ($signature.Status -ne 'Valid') {
        throw "The OpenSSL installer signature is not valid (status: $($signature.Status)); refusing to run it."
    }

    Write-Host 'Starting the signed OpenSSL installer. Complete its setup wizard, then return here.'
    $installerProcess = Start-Process -FilePath $installerPath -Wait -PassThru
    if ($installerProcess.ExitCode -notin @(0, 3010)) {
        throw "OpenSSL installer exited with code $($installerProcess.ExitCode)."
    }

    $installedPath = & $findInstalledOpenSsl
    if ($installedPath) { return $installedPath }

    $manualPath = Read-Host 'OpenSSL was installed but not found automatically. Enter the full path to openssl.exe'
    if ($manualPath -and (Test-Path -LiteralPath $manualPath -PathType Leaf)) {
        return (Resolve-Path -LiteralPath $manualPath).Path
    }

    throw 'OpenSSL installation completed, but openssl.exe could not be located. Rerun the generator and enter its full path.'
}

function Invoke-OpenSsl {
    param([string[]] $Arguments)

    & $openssl @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "Команда OpenSSL завершилася з кодом $LASTEXITCODE. Сертифікати не вважаються створеними успішно."
    }
}

function ConvertFrom-SecureStringValue {
    param([System.Security.SecureString] $Value)

    $pointer = [Runtime.InteropServices.Marshal]::SecureStringToBSTR($Value)
    try {
        return [Runtime.InteropServices.Marshal]::PtrToStringBSTR($pointer)
    }
    finally {
        [Runtime.InteropServices.Marshal]::ZeroFreeBSTR($pointer)
    }
}

function Get-DefaultLanIpAddress {
    $route = Get-NetRoute -DestinationPrefix '0.0.0.0/0' -ErrorAction SilentlyContinue |
        Sort-Object RouteMetric, InterfaceMetric |
        Select-Object -First 1

    if (-not $route) {
        throw 'Не вдалося визначити активний мережевий інтерфейс. Передайте LAN IP через -IpAddress.'
    }

    $address = Get-NetIPAddress -InterfaceIndex $route.InterfaceIndex -AddressFamily IPv4 -ErrorAction SilentlyContinue |
        Where-Object { $_.IPAddress -notlike '169.254.*' } |
        Select-Object -First 1 -ExpandProperty IPAddress

    if (-not $address) {
        throw 'Не вдалося визначити LAN IPv4-адресу. Передайте її через -IpAddress.'
    }
    return $address
}

function Test-IpAddress {
    param([string] $Value)
    $parsed = $null
    if (-not [System.Net.IPAddress]::TryParse($Value, [ref] $parsed) -or
        $parsed.AddressFamily -ne [System.Net.Sockets.AddressFamily]::InterNetwork) {
        throw "Некоректна IPv4-адреса для сертифіката: $Value"
    }
}

$openssl = Resolve-OpenSsl -Path $OpenSslPath
if (-not $IpAddress -or $IpAddress.Count -eq 0) {
    $IpAddress = @(Get-DefaultLanIpAddress)
}
$IpAddress = @($IpAddress | Select-Object -Unique)
$DnsName = @($DnsName | Where-Object { $_ } | Select-Object -Unique)

foreach ($address in $IpAddress) { Test-IpAddress -Value $address }
foreach ($name in $DnsName) {
    if ($name.Length -gt 253 -or $name -notmatch '^[A-Za-z0-9.-]+$') {
        throw "Некоректне DNS-ім'я для сертифіката: $name"
    }
}

$sslDirectoryExisted = Test-Path -LiteralPath $sslDirectory
if ($sslDirectoryExisted) {
    $existingFiles = @(Get-ChildItem -LiteralPath $sslDirectory -Force -ErrorAction SilentlyContinue)
    if ($existingFiles.Count -gt 0) {
        throw "Папка SSL вже містить файли. Щоб не перезаписати приватні ключі або сертифікати, збережіть їх і очистьте папку вручну перед повторним запуском: $sslDirectory"
    }
}

$securePassphrase = Read-Host 'Enter a passphrase for the encrypted root CA key' -AsSecureString
$secureConfirmation = Read-Host 'Confirm the root CA key passphrase' -AsSecureString
try {
    $rootPassphrase = ConvertFrom-SecureStringValue -Value $securePassphrase
    $confirmation = ConvertFrom-SecureStringValue -Value $secureConfirmation
    if ($rootPassphrase -cne $confirmation) {
        throw 'The passphrases did not match. No certificate files were created; run the generator again.'
    }
    if ($rootPassphrase -notmatch '^[\x20-\x7E]+$') {
        throw 'The root CA key passphrase must contain printable ASCII characters and cannot be empty.'
    }
}
finally {
    $securePassphrase.Dispose()
    $secureConfirmation.Dispose()
    $confirmation = $null
}

$config = @'
[ req ]
distinguished_name = req_distinguished_name
prompt = no
[ req_distinguished_name ]
CN = Whisper Web Local Development CA
[ v3_ca ]
basicConstraints = critical,CA:TRUE,pathlen:0
keyUsage = critical,keyCertSign,cRLSign
subjectKeyIdentifier = hash
authorityKeyIdentifier = keyid:always,issuer
[ server_cert ]
basicConstraints = critical,CA:FALSE
keyUsage = critical,digitalSignature,keyEncipherment
extendedKeyUsage = serverAuth
subjectKeyIdentifier = hash
authorityKeyIdentifier = keyid,issuer
subjectAltName = @alt_names
[ alt_names ]
'@

$sanLines = @('DNS.1 = localhost')
$dnsIndex = 2
foreach ($name in $DnsName) {
    if ($name -ne 'localhost') {
        $sanLines += "DNS.$dnsIndex = $name"
        $dnsIndex++
    }
}
$ipIndex = 1
foreach ($address in $IpAddress) {
    $sanLines += "IP.$ipIndex = $address"
    $ipIndex++
}
$config += ($sanLines -join "`n") + "`n"

$generationStarted = $false
try {
    [Environment]::SetEnvironmentVariable($passphraseVariable, $rootPassphrase, 'Process')
    if (-not $sslDirectoryExisted) {
        New-Item -ItemType Directory -Path $sslDirectory | Out-Null
    }
    $generationStarted = $true
    Set-Content -LiteralPath $opensslConfigPath -Value $config -Encoding ascii

    # The encrypted root CA key passphrase is passed through a short-lived process environment variable.
    Invoke-OpenSsl -Arguments @(
        'genpkey', '-algorithm', 'RSA', '-pkeyopt', 'rsa_keygen_bits:3072',
        '-aes-256-cbc', '-pass', "env:$passphraseVariable",
        '-out', (Join-Path $sslDirectory 'rootCA.key')
    )
    Invoke-OpenSsl -Arguments @(
        'req', '-x509', '-new', '-sha256', '-days', '3650',
        '-key', (Join-Path $sslDirectory 'rootCA.key'),
        '-passin', "env:$passphraseVariable",
        '-out', (Join-Path $sslDirectory 'rootCA.crt'),
        '-config', $opensslConfigPath, '-extensions', 'v3_ca'
    )

    Invoke-OpenSsl -Arguments @(
        'genpkey', '-algorithm', 'RSA', '-pkeyopt', 'rsa_keygen_bits:2048',
        '-out', (Join-Path $sslDirectory 'server.key')
    )
    Invoke-OpenSsl -Arguments @(
        'req', '-new', '-sha256', '-key', (Join-Path $sslDirectory 'server.key'),
        '-out', (Join-Path $sslDirectory 'server.csr'),
        '-subj', '/CN=Whisper Web Local Server', '-config', $opensslConfigPath
    )
    Invoke-OpenSsl -Arguments @(
        'x509', '-req', '-sha256', '-days', '397',
        '-in', (Join-Path $sslDirectory 'server.csr'),
        '-CA', (Join-Path $sslDirectory 'rootCA.crt'),
        '-CAkey', (Join-Path $sslDirectory 'rootCA.key'),
        '-passin', "env:$passphraseVariable", '-CAcreateserial',
        '-out', (Join-Path $sslDirectory 'server.crt'),
        '-extfile', $opensslConfigPath, '-extensions', 'server_cert'
    )
    Remove-Item -LiteralPath (Join-Path $sslDirectory 'server.csr') -Force
    Remove-Item -LiteralPath (Join-Path $sslDirectory 'rootCA.srl') -Force -ErrorAction SilentlyContinue

    Write-Host "Сертифікати створено в: $sslDirectory"
    Write-Host 'Для HTTPS-сервера використовуйте server.crt і server.key.'
    Write-Host 'На iPhone/iPad потрібно встановити rootCA.crt і окремо ввімкнути повну довіру до кореневого сертифіката.'
    Write-Host "SAN адреси: $(@($DnsName + $IpAddress + 'localhost') -join ', ')"
}
catch {
    if ($generationStarted) {
        foreach ($fileName in @('rootCA.key', 'rootCA.crt', 'server.key', 'server.csr', 'server.crt', 'rootCA.srl')) {
            Remove-Item -LiteralPath (Join-Path $sslDirectory $fileName) -Force -ErrorAction SilentlyContinue
        }
        if (-not $sslDirectoryExisted -and (Test-Path -LiteralPath $sslDirectory -PathType Container)) {
            Remove-Item -LiteralPath $sslDirectory -Force -ErrorAction SilentlyContinue
        }
    }
    throw
}
finally {
    Remove-Item -LiteralPath $opensslConfigPath -Force -ErrorAction SilentlyContinue
    [Environment]::SetEnvironmentVariable($passphraseVariable, $null, 'Process')
    $rootPassphrase = $null
}

