# Windows build tools only. The runtime DLLs are installed by the app.
# https://developer.download.nvidia.com/compute/cuda/redist/redistrib_13.2.0.json
param([Parameter(Mandatory)][string]$Destination)

$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
$base = 'https://developer.download.nvidia.com/compute/cuda/redist'
$packages = @{
    'cuda_nvcc'   = 'a6bacac79adb923e310eb39f2b86d4d9e756c896d035dfead50c69403eca4661'
    'cuda_cccl'   = 'fb61bbca384ea9e5722f3b77cfdd635c916f33593d187562510ce14831aa629a'
    'cuda_cudart' = '906b430b53e6396f7cbaa6874fbe7f9307a184e830b119a4ad3f58dc6e0165c6'
    'cuda_crt'    = '02892bd6bc7ec832c5fc6fc794491803166ee8455bd87d52976c4b195b76c8e7'
    'libnvvm'     = 'ef2a24cf40f9394e2f13df5a8a7315c65325103006a53692cd12b8c48431e372'
}
New-Item -ItemType Directory -Path $Destination -Force | Out-Null
foreach ($name in $packages.Keys) {
    $version = if ($name -eq 'cuda_cccl') { '13.2.27' } else { '13.2.51' }
    $archive = "$name-windows-x86_64-$version-archive.zip"
    $zip = Join-Path $Destination $archive
    if (!(Test-Path -LiteralPath $zip)) {
        Invoke-WebRequest "$base/$name/windows-x86_64/$archive" -OutFile $zip -MaximumRetryCount 3
    }
    if ((Get-FileHash -LiteralPath $zip -Algorithm SHA256).Hash -ne $packages[$name]) {
        throw "Unexpected SHA-256 for $archive"
    }
    tar.exe -xf $zip -C $Destination --strip-components=1
    if ($LASTEXITCODE) { throw "Cannot extract $archive" }
}
