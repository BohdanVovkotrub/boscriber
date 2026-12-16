@echo off
setlocal
cd /d "%~dp0"

echo ==========================================
echo   Whisper Web - local TLS certificates
echo ==========================================
echo.
echo Enter the addresses used to open the application.
echo Separate multiple values with commas or semicolons.
echo Enter IP addresses or DNS names only, without https:// or a port.
echo.

set "WHISPER_SSL_IPS="
set /p "WHISPER_SSL_IPS=LAN IPv4 addresses (Enter to detect automatically): "
set "WHISPER_SSL_DNS_NAMES="
set /p "WHISPER_SSL_DNS_NAMES=DNS names (Enter to use this computer name): "
set "WHISPER_SSL_OPENSSL_PATH="
set /p "WHISPER_SSL_OPENSSL_PATH=Full path to openssl.exe (Enter to search PATH): "

echo.
echo Certificate generation is about to start.
echo OpenSSL will prompt for the root certificate private key passphrase.
echo.

powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass -Command "& { $params = @{}; if ($env:WHISPER_SSL_IPS) { $params.IpAddress = @($env:WHISPER_SSL_IPS -split '[,; ]+' | Where-Object { $_ }) }; if ($env:WHISPER_SSL_DNS_NAMES) { $params.DnsName = @($env:WHISPER_SSL_DNS_NAMES -split '[,; ]+' | Where-Object { $_ }) }; if ($env:WHISPER_SSL_OPENSSL_PATH) { $params.OpenSslPath = $env:WHISPER_SSL_OPENSSL_PATH }; try { & '.\create-local-ssl.ps1' @params; exit 0 } catch { Write-Error $_; exit 1 } }"
set "RESULT=%ERRORLEVEL%"

echo.
if "%RESULT%"=="0" (
    echo Certificates created successfully.
) else (
    echo Certificate generation failed. Exit code: %RESULT%
)
echo.
pause
exit /b %RESULT%
