[CmdletBinding(PositionalBinding = $false)]
param(
    [ValidateSet('Debug', 'Release', 'RelWithDebInfo')][string]$Configuration = 'Release',
    [Parameter(ValueFromRemainingArguments = $true)][string[]]$ApplicationArguments
)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$runtime = Join-Path $root "build\windows-vs2022\bin\$Configuration"
$exe = Join-Path $runtime 'HRenderNew.exe'
if (!(Test-Path -LiteralPath $exe)) { throw 'Build HRenderNew first with tools/build-hrender.ps1.' }
if (!$ApplicationArguments -or $ApplicationArguments.Count -eq 0) {
    $ApplicationArguments = @('--renderer', 'sspm', '--width', '1920', '--height', '1080', '--camera-focal-length', '66', '--camera-target-y', '0.990944', '--camera-target-z', '0', '--seed', '1792674515')
}
Push-Location $runtime
try { & $exe @ApplicationArguments; $result = $LASTEXITCODE } finally { Pop-Location }
exit $result
