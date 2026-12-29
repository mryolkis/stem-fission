# Run from the checkout root after a release build.
$ErrorActionPreference = 'Stop'
$name = 'stem-fission-windows-x64.zip'
$archive = Join-Path 'dist' $name
$items = @(
    'target/release/stem-fission.exe', 'target/release/stem-fission-gui.exe',
    'target/release/stem_fission_core.dll', 'target/release/stem_fission_core.dll.lib'
)
New-Item -ItemType Directory -Force -Path 'dist' | Out-Null
Compress-Archive -LiteralPath $items -DestinationPath $archive -CompressionLevel Optimal -Force
