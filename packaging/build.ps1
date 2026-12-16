param([string]$Version = "")
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)
if (-not $Version) { $Version = (python -c "import murmur; print(murmur.__version__)").Trim() }
Write-Host "Building Murmur $Version"

python -m pip install --upgrade pyinstaller
python -m PyInstaller packaging/murmur.spec --noconfirm --clean
if ($LASTEXITCODE -ne 0) { throw "PyInstaller failed" }

# Smoke test the frozen app (windowed exe: wait for it explicitly)
$tmpDir = if ($env:RUNNER_TEMP) { $env:RUNNER_TEMP } else { $env:TEMP }
$smoke = Join-Path $tmpDir "murmur-smoke.txt"
Remove-Item $smoke -ErrorAction SilentlyContinue
$p = Start-Process -FilePath "dist\Murmur\Murmur.exe" -ArgumentList "--smoke-test", "`"$smoke`"" -Wait -PassThru
$result = Get-Content $smoke -ErrorAction SilentlyContinue
if ($p.ExitCode -ne 0 -or -not ($result -like "ok*")) { throw "Smoke test failed (exit $($p.ExitCode)): $result" }
Write-Host "Smoke test: $result"

# Portable zip
$zip = "dist\Murmur-$Version-portable-win64.zip"
Remove-Item $zip -ErrorAction SilentlyContinue
Compress-Archive -Path "dist\Murmur\*" -DestinationPath $zip

# Installer
$iscc = "${env:ProgramFiles(x86)}\Inno Setup 6\ISCC.exe"
if (-not (Test-Path $iscc)) {
  choco install innosetup -y --no-progress
  if (-not (Test-Path $iscc)) { throw "Inno Setup not found at $iscc" }
}
& $iscc "/DAppVersion=$Version" "packaging\murmur.iss"
if ($LASTEXITCODE -ne 0) { throw "Inno Setup failed" }
Get-ChildItem dist -File | Format-Table Name, Length
