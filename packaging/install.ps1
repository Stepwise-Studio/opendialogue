# OpenDialogue Windows installer: binaries + Start Menu shortcut + models.
# Models download once (SHA-256 verified); afterwards the app is fully offline.
param(
    [switch]$SkipModels,
    [switch]$ModelsOnly,
    [switch]$WithWhisper
)

$ErrorActionPreference = "Stop"

$InstallDir = Join-Path $env:LOCALAPPDATA "Programs\OpenDialogue"
$DataDir = Join-Path $env:LOCALAPPDATA "OpenDialogue"
$ModelsDir = Join-Path $DataDir "models"
$StartMenu = Join-Path $env:APPDATA "Microsoft\Windows\Start Menu\Programs"
$StartupDir = Join-Path $env:APPDATA "Microsoft\Windows\Start Menu\Programs\Startup"

function Download-Verified {
    param([string]$Url, [string]$Dest, [string]$ExpectedSha, [string]$Label)
    New-Item -ItemType Directory -Force -Path (Split-Path -Parent $Dest) | Out-Null
    if ((Test-Path $Dest) -and $ExpectedSha) {
        $actual = (Get-FileHash -Algorithm SHA256 -LiteralPath $Dest).Hash.ToLower()
        if ($actual -eq $ExpectedSha.ToLower()) {
            Write-Host "  ok (cached): $Label"
            return
        }
    }
    Write-Host "  downloading: $Label"
    $tmp = "$Dest.tmp"
    curl.exe -fL --progress-bar -o $tmp $Url
    if ($LASTEXITCODE -ne 0) { throw "Failed to download $Label" }
    if ($ExpectedSha) {
        $actual = (Get-FileHash -Algorithm SHA256 -LiteralPath $tmp).Hash.ToLower()
        if ($actual -ne $ExpectedSha.ToLower()) {
            Remove-Item -Force $tmp -ErrorAction SilentlyContinue
            throw "Checksum mismatch for $Label"
        }
    }
    Move-Item -Force $tmp $Dest
    Write-Host "  installed: $Label"
}

function New-Shortcut {
    param([string]$ShortcutPath, [string]$TargetPath, [string]$WorkingDir)
    $wsh = New-Object -ComObject WScript.Shell
    $sc = $wsh.CreateShortcut($ShortcutPath)
    $sc.TargetPath = $TargetPath
    $sc.WorkingDirectory = $WorkingDir
    $sc.Save()
}

$Here = Split-Path -Parent $MyInvocation.MyCommand.Path
if (-not $ModelsOnly -and (-not (Test-Path (Join-Path $Here "opendialogue.exe")))) {
    $release = Invoke-RestMethod -Uri "https://api.github.com/repos/Stepwise-Studio/opendialogue/releases/latest" -Headers @{ "User-Agent" = "OpenDialogue" }
    $asset = $release.assets | Where-Object { $_.name -like "*-windows-x86_64.zip" } | Select-Object -First 1
    if (-not $asset) { throw "No Windows release asset found." }
    $tmpDir = Join-Path $env:TEMP ("opendialogue-install-" + $PID)
    New-Item -ItemType Directory -Force -Path $tmpDir | Out-Null
    $zipPath = Join-Path $tmpDir "release.zip"
    Write-Host "Downloading OpenDialogue for Windows ..."
    curl.exe -fL --progress-bar -o $zipPath $asset.browser_download_url
    Expand-Archive -Force -LiteralPath $zipPath -DestinationPath $tmpDir
    $extracted = Get-ChildItem -Path $tmpDir -Recurse -Filter "install.ps1" | Select-Object -First 1
    & $extracted.FullName -SkipModels:$SkipModels -WithWhisper:$WithWhisper
    Remove-Item -Recurse -Force $tmpDir -ErrorAction SilentlyContinue
    exit 0
}

if (-not $ModelsOnly) {
    Write-Host "Installing OpenDialogue to $InstallDir ..."
    New-Item -ItemType Directory -Force -Path $InstallDir | Out-Null
    Copy-Item -Force (Join-Path $Here "opendialogue.exe") (Join-Path $InstallDir "opendialogue.exe")
    Copy-Item -Force (Join-Path $Here "opendialogue-watcher.exe") (Join-Path $InstallDir "opendialogue-watcher.exe")
    New-Shortcut (Join-Path $StartMenu "OpenDialogue.lnk") (Join-Path $InstallDir "opendialogue.exe") $InstallDir
    New-Shortcut (Join-Path $StartupDir "OpenDialogue Watcher.lnk") (Join-Path $InstallDir "opendialogue-watcher.exe") $InstallDir
}

if (-not $SkipModels) {
    Write-Host "Installing models to $ModelsDir (~1 GB, one time only) ..."
    $pkDir = Join-Path $ModelsDir "parakeet-tdt-0.6b-v3-int8"
    $pk = "https://huggingface.co/smcleod/parakeet-tdt-0.6b-v3-int8/resolve/main"
    Download-Verified "$pk/encoder-model.int8.onnx" (Join-Path $pkDir "encoder-model.int8.onnx") "6139d2fa7e1b086097b277c7149725edbab89cc7c7ae64b23c741be4055aff09" "Parakeet TDT encoder (int8)"
    Download-Verified "$pk/decoder_joint-model.int8.onnx" (Join-Path $pkDir "decoder_joint-model.int8.onnx") "eea7483ee3d1a30375daedc8ed83e3960c91b098812127a0d99d1c8977667a70" "Parakeet TDT decoder (int8)"
    Download-Verified "$pk/vocab.txt" (Join-Path $pkDir "vocab.txt") "d58544679ea4bc6ac563d1f545eb7d474bd6cfa467f0a6e2c1dc1c7d37e3c35d" "Parakeet vocabulary"
    Download-Verified "https://huggingface.co/altunenes/parakeet-rs/resolve/main/nemotron-3-diarization/nemotron3_diar_v3.onnx" (Join-Path $ModelsDir "nemotron3_diar_v3.onnx") "c32d6056f1ca52bdd50a74e1e7c66d91e5147bc29f19ffa4c39cbe5452397d15" "Nemotron diarization"
    Download-Verified "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx" (Join-Path $ModelsDir "silero_vad.onnx") "7ed98ddbad84ccac4cd0aeb3099049280713df825c610a8ed34543318f1b2c49" "Silero VAD"
    if ($WithWhisper) {
        Download-Verified "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-large-v3-turbo.bin" (Join-Path $ModelsDir "ggml-large-v3-turbo.bin") "" "Whisper large-v3-turbo (optional fallback)"
    }
}

Write-Host ""
Write-Host "OpenDialogue is installed. Launch it from the Start Menu or:"
Write-Host "  $InstallDir\opendialogue.exe"
