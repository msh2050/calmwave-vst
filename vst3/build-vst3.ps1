# Builds Calmwave.vst3 in .\bundle (Windows). Copy the bundle folder to
# C:\Program Files\Common Files\VST3 and rescan plugins in your music software.
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
cargo build --release
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
$bundle = Join-Path $PSScriptRoot "bundle\Calmwave.vst3\Contents\x86_64-win"
New-Item -ItemType Directory -Force $bundle | Out-Null
Copy-Item "target\release\calmwave_vst3.dll" (Join-Path $bundle "Calmwave.vst3") -Force
$res = Join-Path $PSScriptRoot "bundle\Calmwave.vst3\Contents\Resources"
New-Item -ItemType Directory -Force $res | Out-Null
Copy-Item (Join-Path $PSScriptRoot "..\THIRD-PARTY-LIBRISPEECH.txt") (Join-Path $res "THIRD-PARTY-LIBRISPEECH.txt") -Force
Copy-Item (Join-Path $PSScriptRoot "..\THIRD-PARTY-ESC50.txt") (Join-Path $res "THIRD-PARTY-ESC50.txt") -Force
Write-Host "Built $(Join-Path $PSScriptRoot 'bundle\Calmwave.vst3')"
