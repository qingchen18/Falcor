param(
    [ValidateSet('A', 'B', 'S1')]
    [string]$Mode = 'A',
    [ValidateSet('Waterbox', 'Lens', 'SMS', 'Plane')]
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

$sceneSettings = @{
    Waterbox = @('data/HRender/scenes/water-caustic/waterCausticPhysical.pyscene', '66')
    Lens = @('data/HRender/scenes/caustic-benchmarks/lens-focus.pyscene', '66')
    SMS = @('output/SSPM-Paper-Scenes/SMS-2020-Fig18/slab_falcor9.xml', '33.333333981')
    Plane = @('output/SSPM-Paper-Scenes/PSMS-2025-Plane/plane_falcor9.pyscene', '50')
}
$sceneFile = Join-Path $project $sceneSettings[$Scene][0]
if (-not (Test-Path -LiteralPath $sceneFile -PathType Leaf)) { throw "Scene asset is missing at $sceneFile" }

$launchArgs = @('--renderer', 'sspm-realtime', '--width', '1920', '--height', '1080', '--no-nrd',
    '--realtime-mode', '1', '--quality-no-jitter', '--photon-count', '2600000', '--photon-max-bounces', '24',
    '--realtime-camera-policy', '4', '--scene', $sceneFile, '--camera-focal-length', $sceneSettings[$Scene][1])
if ($Scene -eq 'Waterbox') { $launchArgs += @('--camera-target-y', '.990944', '--camera-target-z', '0') }
if ($Mode -eq 'S1') {
    $launchArgs += @('--realtime-density-gpu', '2', '--realtime-density-samples', '32', '--realtime-density-cooperative')
} else {
    $densityMode = if ($Mode -eq 'A') { '2' } else { '1' }
    $launchArgs += @('--realtime-density-gpu', $densityMode, '--realtime-density-index', '1',
        '--realtime-density-samples', '16', '--realtime-density-pool', '--realtime-density-adaptive')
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
