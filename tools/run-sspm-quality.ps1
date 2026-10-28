[CmdletBinding(PositionalBinding = $false)]
param(
    [ValidateSet('Quality', 'Dynamic', 'V6Native')][string]$Mode = 'Quality',
    [ValidateSet('Debug', 'Release')][string]$Configuration = 'Release',
    [ValidateRange(0, 1600000)][int]$PhotonCount = 0,
    [uint32]$Seed = 1337,
    [ValidateRange(0, 100000000)][int]$FrameLimit = 0
)
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$runtime = Join-Path $projectRoot "build\windows-vs2022\bin\$Configuration"
$exe = Join-Path $runtime 'HRenderNew.exe'
$scene = Join-Path $projectRoot 'data\HRender\scenes\water-caustic\waterCausticPhysical.pyscene'
if (!(Test-Path -LiteralPath $exe)) { throw 'Build HRenderNew first with tools/build-hrender.ps1.' }
if ($PhotonCount -eq 0) { $PhotonCount = if ($Mode -eq 'Dynamic') { 100000 } else { 200000 } }
$applicationOptions = @('--no-nrd', '--width', '1920', '--height', '1080', '--scene', $scene,
    '--camera-focal-length', '66', '--camera-target-y', '0.990944', '--camera-target-z', '0',
    '--photon-count', [string]$PhotonCount, '--seed', [string]$Seed)
if ($Mode -eq 'V6Native') {
    $applicationOptions += @('--renderer', 'sspm-v6', '--v6-aux-cell-bins', '--regenerate-every-frame', '--reference-film-mean')
} else {
    $applicationOptions += @('--renderer', 'sspm-quality', '--quality-stage', '6',
        '--quality-radius-c', '0.015', '--quality-radius-g', '0.05')
    if ($Mode -eq 'Dynamic') { $applicationOptions += @('--quality-no-accumulate', '--quality-fixed-radius') }
}
if ($FrameLimit -gt 0) { $applicationOptions += @('--frames', [string]$FrameLimit) }
Write-Host "SSPM $Mode | 1920x1080 | $PhotonCount fresh photons/frame | NRD off | seed $Seed"
Push-Location $runtime
try { & $exe @applicationOptions; $result = $LASTEXITCODE } finally { Pop-Location }
exit $result
