[CmdletBinding(PositionalBinding = $false)]
param(
    [switch]$GameGI,
    [ValidateSet('ThesisControl', 'WeightedTransmission', 'DeterministicThesis', 'FullBSDF')][string]$Camera = 'DeterministicThesis',
    [ValidateSet('Legacy', 'Consistent')][string]$Transport = 'Legacy',
    [switch]$AdaptiveGuide,
    [switch]$SurfaceGlobal,
    [switch]$CausticFootprint,
    [switch]$ReferenceAlignment,
    [switch]$WorldFootprint,
    [switch]$EfficientWorld,
    [switch]$SurfaceFluxField,
    [ValidateSet(256, 384, 512, 1024)][int]$FieldResolution = 512,
    [switch]$FractionalFieldCoverage,
    [switch]$RefractedGlobalSupport,
    [switch]$GlobalPageHalo,
    [switch]$PlanarGlobal,
    [switch]$DefaultPlanarGlobal,
    [switch]$ScaleSpaceLinePyramid,
    [switch]$NativeScatter,
    [switch]$RgbCaustics,
    [ValidateSet('Balanced', 'Fast', 'Reference')][string]$PhotonSampling = 'Balanced',
    [ValidateSet('Legacy', 'SurfaceB')][string]$Receivers = 'Legacy',
    [ValidateSet('Control', 'Stage1Budget', 'Stage1Quality', 'Stage2Quality', 'SurfaceFlux', 'SurfaceBoundary', 'ViewStability', 'ViewQuality', 'NearField')][string]$Estimate = 'Control',
    [switch]$SmoothGlobal,
    [switch]$CutawayCamera,
    [ValidateRange(1, 64)][int]$MaxBounces = 10,
    [ValidateRange(0, 2)][int]$StatisticsMode = 1,
    [ValidateRange(1, 16000000)][int]$PhotonCount = 3000000,
    [ValidateSet('Default', 'Lens', 'Curved', 'Ring', 'RingMixed', 'Pool', 'Shop', 'Right', 'Left', 'Windows', 'Side', 'Lintel', 'Tree', 'Wall', 'Door', 'Books', 'Street', 'Interior')][string]$Scene = 'Default',
    [ValidateRange(0, 100000000)][int]$FrameLimit = 0,
    [switch]$Headless,
    [string]$Report = '',
    [string]$ScreenshotOut = ''
)
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$runtime = Join-Path $projectRoot 'build/windows-vs2022/bin/Release'
$exe = Join-Path $runtime 'HRenderNew.exe'
if (!(Test-Path -LiteralPath $exe -PathType Leaf)) { throw 'Build HRenderNew first.' }
$srcShaders = Join-Path $projectRoot 'Source/HRender/Shaders/SSPM'
$dstShaders = Join-Path $runtime 'shaders/HRender/Shaders/SSPM'
if ((Test-Path -LiteralPath $srcShaders) -and (Test-Path -LiteralPath $dstShaders)) {
    Copy-Item -Force -Path (Join-Path $srcShaders '*.slang*') -Destination $dstShaders
}
$benchmarkScenes = @{ Lens = 'lens-focus.pyscene'; Curved = 'colored-lens-curved-receiver.pyscene'; Ring = 'glass-ring.pyscene'; RingMixed = 'glass-ring-mixed.pyscene'; Pool = 'courtyard-pool.pyscene' }

if ($GameGI) {
    # Cut after scene initialization so the world anchor matches the moving-camera demo.
    $poses = @{
        Shop    = @{position=@(10.814481,2.135926,-43.372235); target=@(11.663462,2.173274,-42.845133); up=@(-0.031792,0.999302,-0.019601); focal=35}
        Right   = @{position=@(12.671600,3.157000,-46.073700); target=@(11.820843,3.284100,-45.548898); up=@(0,1,0); focal=52}
        Left    = @{position=@(12.671600,3.157000,-46.073700); target=@(12.358043,3.196100,-45.124549); up=@(0,1,0); focal=52}
        Windows = @{position=@(17.886580,2.940000,-55.855990); target=@(18.744886,2.940000,-55.342852); up=@(0,1,0); focal=35}
        Side    = @{position=@(22.005530,2.483871,-66.150004); target=@(22.163314,2.514335,-65.163001); up=@(-0.004819,0.999536,-0.030081); focal=35}
        Lintel  = @{position=@(21.381000,5.672800,-48.234600); target=@(21.673300,5.903900,-47.306600); up=@(0.0003,1,0.0009); focal=35}
        Tree    = @{position=@(12.671600,3.157000,-46.073700); target=@(12.039900,3.129100,-45.299000); up=@(0.0006,1,-0.0007); focal=35}
        Wall    = @{position=@(22.2792,2.7660,-46.3700); target=@(23.1499,2.6810,-45.8855); up=@(0,1,0); focal=35}
        Door    = @{position=@(22.2640,2.9764,-43.9469); target=@(23.1411,2.9977,-43.4671); up=@(-0.0016,1,-0.0009); focal=35}
        Books   = @{position=@(10.814481,2.135926,-43.372235); target=@(11.663462,2.173274,-42.845133); up=@(-0.031792,0.999302,-0.019601); focal=35}
        Street  = @{position=@(12.671600,3.157000,-46.073700); target=@(12.039900,3.129100,-45.299000); up=@(0.0006,1,-0.0007); focal=35}
    }
    $bistro = $env:HRENDER_BISTRO_DIR
    if (!$bistro) { $bistro = 'D:\Project\Thesis\Unused Scenes\Bistro' }
    $exterior = [IO.Path]::Combine($bistro, 'BistroExterior.pyscene')
    if (!$PSBoundParameters.ContainsKey('Scene')) {
        if (Test-Path -LiteralPath $exterior -PathType Leaf) { $Scene = 'Shop' }
        else { Write-Warning 'Bistro not found. Set HRENDER_BISTRO_DIR to use it. Loading the bundled water scene.' }
    }
    if (!$PSBoundParameters.ContainsKey('PhotonCount')) { $PhotonCount = 650000 }
    if (!$PSBoundParameters.ContainsKey('MaxBounces')) { $MaxBounces = 8 }
    # Keep the interactive batch duration separate from the validated CLI limit.
    # A camera cut requires a positive frame count even in the interactive viewer.
    $jobFrames = if ($FrameLimit -gt 0) { $FrameLimit } elseif ($Headless) { 8 } else { [int]::MaxValue }
    $job = @{
        name = $Scene; renderer = 'sspm-gi'; frames = $jobFrames; seed = 1337
        photonCount = $PhotonCount; photonMaxBounces = $MaxBounces; giRisCandidates = 8
        tonemap = $true; cutawayCamera = [bool]$CutawayCamera
    }
    if ($poses.ContainsKey($Scene)) {
        $p = $poses[$Scene]
        $job.scene = $exterior
        $job.cameraFocalLength = $p.focal
        $job.cameraCut = @{position = $p.position; target = $p.target; up = $p.up; frame = [Math]::Min(3, $jobFrames)}
    } elseif ($Scene -eq 'Interior') {
        $job.scene = [IO.Path]::Combine($bistro, 'BistroInterior_Wine.pyscene')
    } elseif ($Scene -eq 'Default') {
        $job.scene = Join-Path $projectRoot 'data/HRender/scenes/water-caustic/waterCausticPhysical.pyscene'
    } else {
        $job.scene = Join-Path $projectRoot ('data/HRender/scenes/caustic-benchmarks/' + $benchmarkScenes[$Scene])
    }
    if (!(Test-Path -LiteralPath $job.scene -PathType Leaf)) { throw "Scene not found: $($job.scene)" }
    $job.scene = (Resolve-Path -LiteralPath $job.scene).Path
    if ($Report) { $job.report = [IO.Path]::GetFullPath($Report) }
    if ($ScreenshotOut) { $job.screenshotOut = [IO.Path]::GetFullPath($ScreenshotOut) }
    $manifest = [IO.Path]::GetTempFileName()
    try {
        $json = ConvertTo-Json -InputObject @($job) -Depth 5
        [IO.File]::WriteAllText($manifest, $json, [Text.UTF8Encoding]::new($false))
        $options = @('--renderer', 'sspm-gi', '--width', '1920', '--height', '1080', '--no-nrd', '--seed', '1337', '--batch-jobs', $manifest)
        if ($Headless) { $options += '--headless' }
        Push-Location $runtime
        try { & $exe @options; $result = $LASTEXITCODE } finally { Pop-Location }
    } finally { Remove-Item -LiteralPath $manifest }
    exit $result
}
if ($Scene -ne 'Default' -and !$benchmarkScenes.ContainsKey($Scene)) { throw 'Bistro views require -GameGI.' }
if ($Transport -eq 'Consistent' -and !$PSBoundParameters.ContainsKey('Camera')) { $Camera = 'WeightedTransmission' }
$cameraPolicy = @{ThesisControl='0'; WeightedTransmission='1'; DeterministicThesis='2'; FullBSDF='3'}[$Camera]
$samplingMode = '1'
$sceneName = 'waterCaustic.pyscene'
if ($AdaptiveGuide -and $Transport -ne 'Consistent') { throw 'Adaptive guiding requires Consistent transport.' }
if ($SurfaceGlobal -and !$AdaptiveGuide) { throw 'Surface Global requires adaptive guiding.' }
if ($CausticFootprint -and !$SurfaceGlobal) { throw 'Caustic footprints require surface Global.' }
if ($ReferenceAlignment -and !$CausticFootprint) { throw 'Reference alignment requires caustic footprints.' }
if ($WorldFootprint -and !$ReferenceAlignment) { throw 'World caustics require reference alignment.' }
if ($EfficientWorld -and !$WorldFootprint) { throw 'G requires world caustic footprints.' }
if ($SurfaceFluxField -and !$EfficientWorld) { throw 'J requires the full-capacity G base.' }
# Keep the explicit field selections used by earlier comparison commands.
if ($DefaultPlanarGlobal -and !$PSBoundParameters.ContainsKey('PlanarGlobal') -and
    !$PSBoundParameters.ContainsKey('FieldResolution') -and !$FractionalFieldCoverage -and
    !$RefractedGlobalSupport -and !$GlobalPageHalo) {
    $PlanarGlobal = $true
}
if ($PlanarGlobal) {
    if (!$SurfaceFluxField -or $Estimate -ne 'NearField' -or $Transport -ne 'Consistent') {
        throw 'Planar Global requires NearField, Consistent transport and the surface flux field.'
    }
    if (!$PSBoundParameters.ContainsKey('FieldResolution')) { $FieldResolution = 256 }
    $FractionalFieldCoverage = $RefractedGlobalSupport = $GlobalPageHalo = $true
}
if ($ScaleSpaceLinePyramid) {
    if (!$EfficientWorld -or $Estimate -ne 'NearField' -or $Transport -ne 'Consistent' -or $SurfaceFluxField) {
        throw 'SS-LPM requires NearField, Consistent transport and G world footprints without SurfaceFluxField.'
    }
    $RefractedGlobalSupport = $GlobalPageHalo = $true
}
if (($NativeScatter -or $RgbCaustics) -and !$PlanarGlobal) { throw 'Native scatter and RGB caustics require Planar Global.' }
if ($RgbCaustics -and !$PSBoundParameters.ContainsKey('Scene')) { $Scene = 'RingMixed' }
if ($FractionalFieldCoverage -and !$SurfaceFluxField) { throw 'Fractional coverage requires the surface flux field.' }
if ($RefractedGlobalSupport -and (!$SurfaceGlobal -or !$CausticFootprint)) { throw 'Refracted Global requires surface Global and caustic footprints.' }
if ($GlobalPageHalo -and !$RefractedGlobalSupport) { throw 'Page halo expansion requires refracted Global support.' }
if ($ReferenceAlignment -and !$PSBoundParameters.ContainsKey('MaxBounces')) { $MaxBounces = 24 }
if ($Transport -eq 'Consistent') {
    if ($Estimate -ne 'NearField' -or $Camera -notin @('WeightedTransmission','FullBSDF')) { throw 'Consistent transport requires NearField and WeightedTransmission or FullBSDF.' }
    $samplingMode = '0'
    $sceneName = 'waterCausticPhysical.pyscene'
}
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
$scenePath = Join-Path $projectRoot ('data/HRender/scenes/water-caustic/' + $sceneName)
if ($Scene -ne 'Default') {
    $scenePath = Join-Path $projectRoot ('data/HRender/scenes/caustic-benchmarks/' + $benchmarkScenes[$Scene])
}
$applicationOptions = @('--renderer', 'sspm-game', '--game-camera-policy', $cameraPolicy,
    '--game-global-retention', $photonSettings[0], '--game-roulette-mode', $photonSettings[1], '--game-emission-strata', $photonSettings[2],
    '--game-statistics-mode', [string]$StatisticsMode,
    '--sampling-mode', $samplingMode, '--no-nrd', '--regenerate-every-frame', '--capture-no-raw',
    '--width', '1920', '--height', '1080', '--photon-count', [string]$PhotonCount, '--seed', '1337',
    '--photon-max-bounces', [string]$MaxBounces,
    '--scene', $scenePath)
if ($Scene -eq 'Default') { $applicationOptions += @('--camera-focal-length', '66', '--camera-target-y', '0.990944', '--camera-target-z', '0') }
if ($Receivers -eq 'SurfaceB') { $applicationOptions += @('--game-surface-mode', '4', '--game-independent-deposit') }
if ($Transport -eq 'Consistent') { $applicationOptions += '--game-consistent-transport' }
if ($AdaptiveGuide) { $applicationOptions += '--game-adaptive-guide' }
if ($SurfaceFluxField) { $applicationOptions += @('--game-flux-field', [string]$FieldResolution) }
if ($FractionalFieldCoverage) { $applicationOptions += '--game-flux-field-fractional' }
if ($RefractedGlobalSupport) { $applicationOptions += '--game-global-refracted-support' }
if ($GlobalPageHalo) { $applicationOptions += '--game-global-page-halo' }
if ($PlanarGlobal) {
    $fieldMode = if ($RgbCaustics) { '17' } elseif ($NativeScatter) { '11' } else { '8' }
    $workMode = if ($NativeScatter -or $RgbCaustics) { '3376' } else { '1328' }
    $applicationOptions += @('--game-flux-field-mode', $fieldMode, '--game-terminal-flux-field', '--game-photon-split-depth', '6',
        '--game-photon-work-mode', $workMode, '--game-cache-receiver-geometry')
}
if ($ScaleSpaceLinePyramid) {
    $applicationOptions += @('--game-caustic-scanline', '48', '--game-photon-split-depth', '6',
        '--game-photon-work-mode', '3376', '--game-cache-receiver-geometry')
}
if ($SurfaceGlobal) { $applicationOptions += '--game-surface-global' }
if ($CausticFootprint) { $applicationOptions += '--game-caustic-footprint' }
if ($ReferenceAlignment) { $applicationOptions += @('--game-reference-alignment', '3') }
if ($WorldFootprint) { $applicationOptions += @('--game-world-footprint', $(if ($EfficientWorld) {'2'} else {'1'})) }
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
if ($Headless) { $applicationOptions += '--headless' }
if ($Report) { $applicationOptions += @('--report', [IO.Path]::GetFullPath($Report)) }
if ($ScreenshotOut) { $applicationOptions += @('--screenshot-out', [IO.Path]::GetFullPath($ScreenshotOut)) }
Push-Location $runtime
try { & $exe @applicationOptions; $result = $LASTEXITCODE } finally { Pop-Location }
exit $result
