# End-to-end smoke for RoboLang on Windows laptop
$ErrorActionPreference = "Continue"
$Repo = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $Repo
$env:PYTHONUTF8 = "1"
$py = Join-Path $Repo ".venv\Scripts\python.exe"
if (-not (Test-Path $py)) { $py = "python" }

Write-Host "=== verify_package ==="
& $py scripts\verify_package.py
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "=== multi-smoke ==="
& $py bringup.py multi-smoke
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "=== pytest modularity ==="
& $py -m pytest tests\test_modularity.py -q
Write-Host "Smoke complete."
