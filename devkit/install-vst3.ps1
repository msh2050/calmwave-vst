<#
  Install a built .vst3 into the system VST3 folder and verify it.

  Usage:
    powershell -File devkit\install-vst3.ps1 -Bundle vst3\bundle\Calmwave.vst3

  - Re-launches itself elevated (UAC prompt) when not already an administrator.
  - Refuses to continue if a known host is running (it would lock the DLL).
  - Backs up the installed DLL to <bundle folder>\..\_installed-backups\ (timestamped).
  - Verifies the installed file has the same SHA-256 as the build and exits non-zero otherwise.
#>
param(
    [Parameter(Mandatory = $true)][string]$Bundle,
    [string]$Dest = 'C:\Program Files\Common Files\VST3',
    [string[]]$Hosts = @('reaper', 'soundcraft', 'Cakewalk', 'Ableton Live 12 Suite', 'FL64', 'Reaper')
)
$ErrorActionPreference = 'Stop'

$Bundle = (Resolve-Path $Bundle).Path
$name = Split-Path $Bundle -Leaf
$srcDll = Join-Path $Bundle "Contents\x86_64-win\$name"
if (-not (Test-Path $srcDll)) { throw "No DLL at $srcDll (is -Bundle a built .vst3 folder?)" }

$running = Get-Process -ErrorAction SilentlyContinue | Where-Object { $Hosts -contains $_.ProcessName }
if ($running) {
    Write-Host "Close these first (they lock the plugin): $(($running | Select-Object -ExpandProperty ProcessName -Unique) -join ', ')"
    exit 3
}

$isAdmin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
if (-not $isAdmin) {
    $argList = @('-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', $MyInvocation.MyCommand.Path, '-Bundle', $Bundle, '-Dest', $Dest)
    $p = Start-Process powershell -ArgumentList $argList -Verb RunAs -Wait -PassThru
    exit $p.ExitCode
}

$dstDir = Join-Path $Dest $name
$dstDll = Join-Path $dstDir "Contents\x86_64-win\$name"
if (Test-Path $dstDll) {
    $bakDir = Join-Path (Split-Path $Bundle -Parent) '_installed-backups'
    New-Item -ItemType Directory -Force $bakDir | Out-Null
    $bak = Join-Path $bakDir ($name + '-' + (Get-Date -Format 'yyyyMMdd-HHmmss'))
    Copy-Item $dstDll $bak -Force
    Write-Host "Backed up installed DLL to $bak"
}
New-Item -ItemType Directory -Force (Split-Path $dstDll) | Out-Null
Copy-Item (Join-Path $Bundle 'Contents\*') (Join-Path $dstDir 'Contents') -Recurse -Force

if ((Get-FileHash $srcDll).Hash -ne (Get-FileHash $dstDll).Hash) { Write-Host 'HASH MISMATCH after copy'; exit 1 }
Write-Host "Installed OK: $dstDll"
