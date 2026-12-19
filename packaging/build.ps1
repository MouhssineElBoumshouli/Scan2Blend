# Builds dist\Scan2Blend-Setup.exe. Needs uv (https://docs.astral.sh/uv/) and internet the first time.
#   powershell -ExecutionPolicy Bypass -File packaging\build.ps1
$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot
$build = "$root\.build"
$python = "$build\venv\Scripts\python.exe"
$iscc = "$build\inno\tools\ISCC.exe"
$samples = 'nutella-jar', 'wooden-tray', 'mug', 'blue-cup'

function Assert-Success([string]$step) { if ($LASTEXITCODE -ne 0) { throw "$step failed" } }

New-Item -ItemType Directory -Force $build | Out-Null
if (-not (Test-Path $python)) {
    uv venv --python 3.11 "$build\venv"; Assert-Success 'Creating the Python environment'
    # The processor-only PyTorch works on every laptop and is far smaller than the NVIDIA one.
    uv pip install --python $python torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu; Assert-Success 'Installing PyTorch'
    uv pip install --python $python -r "$PSScriptRoot\requirements.txt"; Assert-Success 'Installing packages'
}
if (-not (Test-Path $iscc)) {
    Invoke-WebRequest https://www.nuget.org/api/v2/package/Tools.InnoSetup/6.4.3 -OutFile "$build\inno.zip" -UseBasicParsing
    Expand-Archive "$build\inno.zip" "$build\inno" -Force
}

# Only these named objects ship: other results may show someone's home.
if (Test-Path "$build\samples") { Remove-Item "$build\samples" -Recurse -Force }
foreach ($name in $samples) {
    $target = "$build\samples\$name"
    New-Item -ItemType Directory -Force $target | Out-Null
    Copy-Item "$root\outputs\app\$name\*" $target -Exclude log.txt, *.blend1
}

& $python -m PyInstaller "$PSScriptRoot\scan2blend.spec" --noconfirm --log-level ERROR --distpath "$build\dist" --workpath "$build\work"
Assert-Success 'PyInstaller'
# Loads every library, so a missing one stops the build here and not on someone's laptop.
& "$build\dist\Scan2Blend\scan2blend-worker.exe" --help | Out-Null; Assert-Success 'Starting the worker'
$version = [regex]::Match((Get-Content "$root\app\updates.py" -Raw), 'VERSION = "([\d.]+)"').Groups[1].Value
& $iscc /Qp "/DAppVersion=$version" "$PSScriptRoot\installer.iss"
Assert-Success 'Inno Setup'
Get-Item "$root\dist\Scan2Blend-Setup.exe" | Select-Object FullName, @{ n = 'MB'; e = { [math]::Round($_.Length / 1MB) } }
