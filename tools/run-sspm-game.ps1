[CmdletBinding(PositionalBinding = $false)]
param(
    [ValidateSet('ThesisControl', 'WeightedTransmission', 'DeterministicThesis')][string]$Camera = 'DeterministicThesis',
    [ValidateRange(1, 16000000)][int]$PhotonCount = 3000000,
    [ValidateRange(0, 100000000)][int]$FrameLimit = 0
)
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$runtime = Join-Path $projectRoot 'build/windows-vs2022/bin/Release'
$exe = Join-Path $runtime 'HRenderNew.exe'
if (!(Test-Path -LiteralPath $exe -PathType Leaf)) { throw 'Build HRenderNew first.' }
$cameraPolicy = @{ThesisControl='0'; WeightedTransmission='1'; DeterministicThesis='2'}[$Camera]
$applicationOptions = @('--renderer', 'sspm-game', '--game-camera-policy', $cameraPolicy,
    '--sampling-mode', '1', '--no-nrd', '--regenerate-every-frame', '--capture-no-raw',
    '--width', '1920', '--height', '1080', '--photon-count', [string]$PhotonCount, '--seed', '1337',
    '--scene', (Join-Path $projectRoot 'data/HRender/scenes/water-caustic/waterCaustic.pyscene'),
    '--camera-focal-length', '66', '--camera-target-y', '0.990944', '--camera-target-z', '0')
if ($FrameLimit -gt 0) { $applicationOptions += @('--frames', [string]$FrameLimit) }
Push-Location $runtime
try { & $exe @applicationOptions; $result = $LASTEXITCODE } finally { Pop-Location }
exit $result
