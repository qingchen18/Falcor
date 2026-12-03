param(
    [ValidateSet('SSLPM', 'O256', 'DirectionalShare', 'Realtime', 'DenseField', 'A', 'B', 'S1', 'Screen', 'VisibleCells', 'ImpactDensity', 'ResidualPyramid', 'OpticalSpans')]
    [string]$Mode = 'SSLPM',
    [ValidateSet('Waterbox', 'Lens', 'Curved', 'RingMixed', 'SMS', 'Plane')]
    [string]$Scene = 'Waterbox',
    [uint32]$Frames = 0,
    [string]$Report,
    [switch]$Headless
)

$ErrorActionPreference = 'Stop'
$project = Split-Path -Parent $PSScriptRoot
$runtime = Join-Path $project 'build/windows-vs2022/bin/Release'
$executable = Join-Path $runtime 'HRenderNew.exe'
if (-not (Test-Path -LiteralPath $executable -PathType Leaf)) {
    throw 'Build the HRenderNew Release target before starting the paper prototype.'
}
if ($Headless -and $Frames -eq 0) { throw '-Headless requires -Frames greater than zero.' }
if (-not $PSBoundParameters.ContainsKey('Mode') -and $Scene -in @('SMS','Plane')) {
    # Preserve the published scenes' existing material/transport preset.
    $Mode = 'A'
}

$sceneSettings = @{
    Waterbox = @('data/HRender/scenes/water-caustic/waterCausticPhysical.pyscene', '66')
    Lens = @('data/HRender/scenes/caustic-benchmarks/lens-focus.pyscene', '66')
    Curved = @('data/HRender/scenes/caustic-benchmarks/colored-lens-curved-receiver.pyscene', '66')
    RingMixed = @('data/HRender/scenes/caustic-benchmarks/glass-ring-mixed.pyscene', '66')
    SMS = @('output/SSPM-Paper-Scenes/SMS-2020-Fig18/slab_falcor9.xml', '33.333333981')
    Plane = @('output/SSPM-Paper-Scenes/PSMS-2025-Plane/plane_falcor9.pyscene', '50')
}
$sceneFile = Join-Path $project $sceneSettings[$Scene][0]
if (-not (Test-Path -LiteralPath $sceneFile -PathType Leaf)) { throw "Scene asset is missing at $sceneFile" }

$launchArgs = @('--width', '1920', '--height', '1080', '--no-nrd', '--photon-count', '2600000',
    '--photon-max-bounces', '24', '--scene', $sceneFile, '--camera-focal-length', $sceneSettings[$Scene][1])
if ($Mode -eq 'O256') {
    $launchArgs += @('--renderer', 'sspm-game', '--seed', '1337', '--regenerate-every-frame',
        '--game-surface-boundary', '7', '--game-photon-sequence', '2', '--game-smooth-global',
        '--game-roulette-mode', '3', '--game-consistent-transport', '--sampling-mode', '0',
        '--game-camera-policy', '1', '--game-adaptive-guide', '--game-surface-global', '--game-caustic-footprint',
        '--game-reference-alignment', '3', '--game-world-footprint', '2', '--game-global-refracted-support',
        '--game-global-page-halo', '--game-photon-split-depth', '6', '--game-photon-work-mode', '3376',
        '--game-cache-receiver-geometry', '--game-global-retention', '1', '--game-emission-strata', '1',
        '--game-split-estimate', '--game-surface-flux', '--game-statistics-mode', '0',
        '--game-flux-field', '256', '--game-flux-field-fractional', '--game-flux-field-mode', '11', '--game-terminal-flux-field')
} elseif ($Mode -in @('SSLPM', 'DirectionalShare', 'Realtime', 'DenseField', 'Screen', 'VisibleCells', 'ImpactDensity', 'ResidualPyramid', 'OpticalSpans')) {
    $scanlineMode = @{SSLPM='48'; DirectionalShare='45'; Realtime='40'; DenseField='34'; Screen='12'; VisibleCells='17'; ImpactDensity='19'; ResidualPyramid='27'; OpticalSpans='31'}[$Mode]
    $workMode = if ($Mode -eq 'SSLPM') { '3376' } else { '48' }
    $launchArgs += @('--renderer', 'sspm-game', '--seed', '1337', '--regenerate-every-frame',
        '--game-surface-boundary', '7', '--game-photon-sequence', '2', '--game-smooth-global',
        '--game-roulette-mode', '3', '--game-consistent-transport', '--sampling-mode', '0',
        '--game-camera-policy', '1', '--game-adaptive-guide', '--game-surface-global', '--game-caustic-footprint',
        '--game-reference-alignment', '3', '--game-world-footprint', '2', '--game-global-refracted-support',
        '--game-global-page-halo', '--game-photon-split-depth', '6', '--game-photon-work-mode', $workMode,
        '--game-cache-receiver-geometry', '--game-global-retention', '1', '--game-emission-strata', '1',
        '--game-split-estimate', '--game-surface-flux', '--game-statistics-mode', '0', '--game-caustic-scanline', $scanlineMode)
} else {
    $launchArgs += @('--renderer', 'sspm-realtime', '--realtime-mode', '1', '--quality-no-jitter', '--realtime-camera-policy', '4')
    if ($Scene -eq 'Waterbox') { $launchArgs += @('--camera-target-y', '.990944', '--camera-target-z', '0') }
    if ($Mode -eq 'S1') {
        $launchArgs += @('--realtime-density-gpu', '2', '--realtime-density-samples', '32', '--realtime-density-cooperative')
    } else {
        $densityMode = if ($Mode -eq 'A') { '2' } else { '1' }
        $launchArgs += @('--realtime-density-gpu', $densityMode, '--realtime-density-index', '1',
            '--realtime-density-samples', '16', '--realtime-density-pool', '--realtime-density-adaptive')
    }
}
if ($Frames -gt 0) { $launchArgs += @('--frames', [string]$Frames) }
if ($Report) { $launchArgs += @('--report', $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Report)) }
if ($Headless) { $launchArgs += '--headless' }

Push-Location -LiteralPath $runtime
try {
    & $executable @launchArgs
    $launchExit = $LASTEXITCODE
} finally {
    Pop-Location
}
exit $launchExit
