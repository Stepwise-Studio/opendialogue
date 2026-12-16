$ErrorActionPreference = "Stop"

Set-Location (Join-Path $PSScriptRoot "..")
$versionLine = Select-String -Path "Cargo.toml" -Pattern '^version\s*=\s*"([^"]+)"' | Select-Object -First 1
$version = $versionLine.Matches[0].Groups[1].Value
$name = "opendialogue-$version-windows-x86_64"
$out = "dist/$name"

Write-Host "Building Windows release binaries (version $version) ..."
cargo build --release
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

if (Test-Path $out) { Remove-Item -Recurse -Force $out }
New-Item -ItemType Directory -Force -Path "$out/packaging" | Out-Null
Copy-Item -Force "target/release/opendialogue.exe" "$out/opendialogue.exe"
Copy-Item -Force "target/release/opendialogue-watcher.exe" "$out/opendialogue-watcher.exe"
Copy-Item -Force "packaging/install.ps1" "$out/install.ps1"
Copy-Item -Force "packaging/install.ps1" "$out/packaging/install.ps1"
Copy-Item -Force "README.md" "$out/README.md"
Copy-Item -Force "LICENSE" "$out/LICENSE"

$zipPath = "dist/$name.zip"
if (Test-Path $zipPath) { Remove-Item -Force $zipPath }
Compress-Archive -Path $out -DestinationPath $zipPath
$hash = (Get-FileHash -Algorithm SHA256 -LiteralPath $zipPath).Hash.ToLower()
"$hash  $name.zip" | Set-Content -NoNewline "$zipPath.sha256"
Write-Host "Wrote $zipPath ($hash)"
