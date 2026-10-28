param([ValidateSet('Debug', 'Release', 'RelWithDebInfo')][string]$Configuration = 'Release')
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
Push-Location $root
try {
    & .\setup.bat
    if ($LASTEXITCODE -ne 0) { throw "Dependency setup failed: $LASTEXITCODE" }
    $cmake = Join-Path $root 'tools\.packman\cmake\bin\cmake.exe'
    & $cmake --preset windows-vs2022
    if ($LASTEXITCODE -ne 0) { throw "Configure failed: $LASTEXITCODE" }
    & $cmake --build build/windows-vs2022 --config $Configuration --target HRenderNew --parallel 4
    if ($LASTEXITCODE -ne 0) { throw "Build failed: $LASTEXITCODE" }
} finally { Pop-Location }
