# Helper: open WSL and run ROS 2 package setup (does NOT install WSL itself).
# Prerequisite: user has already installed Ubuntu on WSL.
# Usage:
#   powershell -ExecutionPolicy Bypass -File scripts/setup_ros2_wsl.ps1

$ErrorActionPreference = "Stop"
$Repo = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$BashScript = Join-Path $Repo "scripts\setup_ros2_wsl.sh"
$drive = $Repo.Substring(0,1).ToLower()
$rest = $Repo.Substring(2).Replace("\", "/")
$wslRepo = "/mnt/$drive/$rest"
$wslScript = "$wslRepo/scripts/setup_ros2_wsl.sh"

Write-Host "Repo (Windows): $Repo"
Write-Host "Repo (WSL):     $wslRepo"
Write-Host "This helper only runs the bash installer inside WSL."
Write-Host "It will NOT run 'wsl --install'. Install Ubuntu yourself first if needed."

$wslCheck = & wsl -l -q 2>$null
if (-not $wslCheck) {
  Write-Host "No WSL distro found. Install Ubuntu from Microsoft Store / 'wsl --install -d Ubuntu', reboot, then re-run."
  exit 2
}

& wsl -e bash -lc "sed -i 's/\r$//' '$wslScript' && bash '$wslScript' '$wslRepo'"
