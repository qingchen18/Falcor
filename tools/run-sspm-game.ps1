[CmdletBinding(PositionalBinding = $false)]
param(
    [ValidateSet('ThesisControl', 'WeightedTransmission', 'DeterministicThesis')][string]$Camera = 'DeterministicThesis',
    [ValidateSet('Balanced', 'Fast', 'Reference')][string]$PhotonSampling = 'Balanced',
    [ValidateSet('Legacy', 'SurfaceB')][string]$Receivers = 'Legacy',
    [ValidateSet('Control', 'Stage1Budget', 'Stage1Quality', 'Stage2Quality', 'SurfaceFlux', 'SurfaceBoundary', 'ViewStability', 'ViewQuality', 'NearField')][string]$Estimate = 'Control',
    [switch]$SmoothGlobal,
    [switch]$CutawayCamera,
    [ValidateRange(1, 64)][int]$MaxBounces = 10,
    [ValidateRange(0, 2)][int]$StatisticsMode = 1,
    [ValidateRange(1, 16000000)][int]$PhotonCount = 3000000,
    [ValidateRange(0, 100000000)][int]$FrameLimit = 0
)
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$runtime = Join-Path $projectRoot 'build/windows-vs2022/bin/Release'
$exe = Join-Path $runtime 'HRenderNew.exe'
if (!(Test-Path -LiteralPath $exe -PathType Leaf)) { throw 'Build HRenderNew first.' }
$cameraPolicy = @{ThesisControl='0'; WeightedTransmission='1'; DeterministicThesis='2'}[$Camera]
$photonSettings = @{Balanced=@('1', '1', '1'); Fast=@('1', '0', '1'); Reference=@('0.3', '0', '0')}[$PhotonSampling]
if ($Estimate -ne 'Control') {
    if ($Receivers -ne 'Legacy' -or $PhotonSampling -ne 'Balanced') { throw 'Separate estimates require Balanced sampling and Legacy receivers.' }
    if (!$PSBoundParameters.ContainsKey('PhotonCount')) { $PhotonCount = if ($Estimate -in @('Stage1Budget', 'SurfaceFlux', 'SurfaceBoundary', 'ViewStability', 'ViewQuality', 'NearField')) { 2600000 } else { 3000000 } }
}
if ($Estimate -eq 'Stage2Quality') {
    $photonSettings = @('1', '2', '1')
    if (!$PSBoundParameters.ContainsKey('PhotonCount')) { $PhotonCount = 2650000 }
    if (!$PSBoundParameters.ContainsKey('StatisticsMode')) { $StatisticsMode = 0 }
}
if ($Estimate -in @('ViewQuality', 'NearField')) { $photonSettings = @('1', '3', '1') }
if ($Estimate -in @('SurfaceFlux', 'SurfaceBoundary', 'ViewStability', 'ViewQuality', 'NearField') -and !$PSBoundParameters.ContainsKey('StatisticsMode')) { $StatisticsMode = 0 }
if ($Estimate -in @('ViewStability', 'ViewQuality', 'NearField') -and !$PSBoundParameters.ContainsKey('SmoothGlobal')) { $SmoothGlobal = $true }
if ($SmoothGlobal -and $Estimate -notin @('SurfaceFlux', 'SurfaceBoundary', 'ViewStability', 'ViewQuality', 'NearField')) { throw 'Smooth Global requires a surface-flux estimate.' }
$applicationOptions = @('--renderer', 'sspm-game', '--game-camera-policy', $cameraPolicy,
    '--game-global-retention', $photonSettings[0], '--game-roulette-mode', $photonSettings[1], '--game-emission-strata', $photonSettings[2],
    '--game-statistics-mode', [string]$StatisticsMode,
    '--sampling-mode', '1', '--no-nrd', '--regenerate-every-frame', '--capture-no-raw',
    '--width', '1920', '--height', '1080', '--photon-count', [string]$PhotonCount, '--seed', '1337',
    '--photon-max-bounces', [string]$MaxBounces,
    '--scene', (Join-Path $projectRoot 'data/HRender/scenes/water-caustic/waterCaustic.pyscene'),
    '--camera-focal-length', '66', '--camera-target-y', '0.990944', '--camera-target-z', '0')
if ($Receivers -eq 'SurfaceB') { $applicationOptions += @('--game-surface-mode', '4', '--game-independent-deposit') }
if ($Estimate -ne 'Control') { $applicationOptions += '--game-split-estimate' }
if ($Estimate -eq 'Stage2Quality') { $applicationOptions += @('--game-trace-mode', '2', '--game-density-mode', '2', '--game-cache-light-layout') }
if ($Estimate -in @('SurfaceFlux', 'SurfaceBoundary', 'ViewStability', 'ViewQuality', 'NearField')) { $applicationOptions += '--game-surface-flux' }
if ($Estimate -eq 'SurfaceBoundary') { $applicationOptions += @('--game-surface-boundary', '2') }
if ($Estimate -eq 'ViewStability') { $applicationOptions += @('--game-surface-boundary', '3', '--game-photon-sequence', '2') }
if ($Estimate -eq 'ViewQuality') { $applicationOptions += @('--game-surface-boundary', '4', '--game-photon-sequence', '2') }
if ($Estimate -eq 'NearField') { $applicationOptions += @('--game-surface-boundary', '7', '--game-photon-sequence', '2') }
if ($CutawayCamera) { $applicationOptions += '--game-cutaway-camera' }
if ($SmoothGlobal) { $applicationOptions += '--game-smooth-global' }
if ($FrameLimit -gt 0) { $applicationOptions += @('--frames', [string]$FrameLimit) }
Push-Location $runtime
try { & $exe @applicationOptions; $result = $LASTEXITCODE } finally { Pop-Location }
exit $result
