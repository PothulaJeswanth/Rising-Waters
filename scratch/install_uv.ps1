$ErrorActionPreference = "Stop"
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

$url = "https://github.com/astral-sh/uv/releases/latest/download/uv-x86_64-pc-windows-msvc.zip"
$zipFile = "$env:TEMP\uv.zip"
$extractDir = "$env:TEMP\uv_extracted"
$binDir = "$env:USERPROFILE\.local\bin"

Write-Host "Downloading uv zip from GitHub..."
Invoke-WebRequest -Uri $url -OutFile $zipFile -UseBasicParsing

Write-Host "Extracting zip..."
if (Test-Path $extractDir) { Remove-Item -Path $extractDir -Recurse -Force }
Expand-Archive -Path $zipFile -DestinationPath $extractDir -Force

Write-Host "Creating bin dir..."
if (!(Test-Path $binDir)) { New-Item -ItemType Directory -Path $binDir -Force }

Write-Host "Moving uv.exe..."
$uvExe = Get-ChildItem -Path $extractDir -Filter "uv.exe" -Recurse | Select-Object -First 1
if ($uvExe) {
    Copy-Item -Path $uvExe.FullName -Destination "$binDir\uv.exe" -Force
    Write-Host "Installed uv.exe successfully to $binDir\uv.exe!"
} else {
    Write-Error "Could not find uv.exe in extracted files"
}
