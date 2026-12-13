[CmdletBinding()]
param([ValidateSet("demo", "local")][string]$Profile = "demo", [switch]$Reload)
$ErrorActionPreference = "Stop"
$env:PYTHONUTF8 = "1"
$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
Set-Location $ProjectRoot
$Python = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $Python)) { throw "Run .\launchers\windows\setup_windows.ps1 first." }
$Arguments = @("scripts/ops/dev.py", "serve", "--profile", $Profile)
if ($Reload) { $Arguments += "--reload" }
& $Python @Arguments
exit $LASTEXITCODE
