[CmdletBinding(PositionalBinding = $false)]
param(
    [ValidateSet('Debug', 'Release')][string]$Configuration = 'Release',
    [ValidateRange(2, 100000000)][int]$PhotonCount = 3000000,
    [uint32]$Seed = 1337,
    [switch]$NativeCamera,
    [switch]$ReferenceDeposition,
    [switch]$ReferenceTraversal
)
$ErrorActionPreference = 'Stop'
$runtime = Join-Path (Split-Path -Parent $PSScriptRoot) "build\windows-vs2022\bin\$Configuration"
$exe = Join-Path $runtime 'HRenderNew.exe'
if (!(Test-Path -LiteralPath $exe)) { throw 'Build HRenderNew first with tools/build-hrender.ps1.' }
$applicationOptions = @('--renderer', 'sspm-v6', '--no-nrd', '--width', '1920', '--height', '1080',
    '--camera-focal-length', '66', '--camera-target-y', '0.990944', '--camera-target-z', '0',
    '--photon-count', [string]$PhotonCount, '--seed', [string]$Seed)
# The old fixed camera choices are a biased compatibility policy. Photon
# sampling stays native; -NativeCamera selects the independent control.
if (!$NativeCamera) { $applicationOptions += '--legacy-camera-sampling' }
if (!$ReferenceDeposition) { $applicationOptions += '--v6-aux-cell-bins' }
if ($ReferenceTraversal) { $applicationOptions += '--reference-photon-traversal' }
Push-Location $runtime
try { & $exe @applicationOptions; $result = $LASTEXITCODE } finally { Pop-Location }
exit $result
