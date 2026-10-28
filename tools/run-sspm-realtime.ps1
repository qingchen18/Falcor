[CmdletBinding(PositionalBinding = $false)]
param(
    [ValidateSet('Raw', 'Stratified', 'Footprints')][string]$Mode = 'Raw',
    [ValidateRange(1, 1600000)][int]$PhotonCount = 200000,
    [uint32]$Seed = 1337,
    [ValidateRange(0, 100000000)][int]$FrameLimit = 0
)
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$runtime = Join-Path $projectRoot 'build\windows-vs2022\bin\Release'
$exe = Join-Path $runtime 'HRenderNew.exe'
$scene = Join-Path $projectRoot 'data\HRender\scenes\water-caustic\waterCausticPhysical.pyscene'
if (!(Test-Path -LiteralPath $exe)) { throw 'Build HRenderNew first with tools/build-hrender.ps1.' }
$modeNumber = @{Raw = '0'; Stratified = '1'; Footprints = '2'}[$Mode]
$applicationOptions = @('--renderer', 'sspm-realtime', '--realtime-mode', $modeNumber,
    '--no-nrd', '--width', '1920', '--height', '1080', '--scene', $scene,
    '--camera-focal-length', '66', '--camera-target-y', '0.990944', '--camera-target-z', '0',
    '--quality-radius-c', '0.015', '--quality-radius-g', '0.05',
    '--photon-count', [string]$PhotonCount, '--seed', [string]$Seed)
if ($FrameLimit -gt 0) { $applicationOptions += @('--frames', [string]$FrameLimit) }
Write-Host "SSPM RT review: $Mode | 1920x1080 | $PhotonCount fresh photons/frame | no history or image denoising"
Push-Location $runtime
try { & $exe @applicationOptions; $result = $LASTEXITCODE } finally { Pop-Location }
exit $result
