[CmdletBinding(PositionalBinding = $false)]
param(
    [ValidateSet('ThesisPort', 'V6LegacyCamera', 'Original', 'LegacySingle', 'NativeSingle', 'TransmissionSingle')]
    [string]$Mode = 'ThesisPort',
    [ValidateSet('Historical', 'Calibration')][string]$Scene = 'Historical',
    [ValidateRange(1, 3000000)][int]$PhotonCount = 3000000,
    [uint32]$Seed = 1337,
    [ValidateRange(0, 100000000)][int]$FrameLimit = 0
)
$ErrorActionPreference = 'Stop'
# Historical presets retain 3M; the RT camera ablations default to their measured 200k budget.
if (!$PSBoundParameters.ContainsKey('PhotonCount') -and $Mode -notin @('ThesisPort', 'V6LegacyCamera')) {
    $PhotonCount = 200000
}
$projectRoot = Split-Path -Parent $PSScriptRoot
$runtime = Join-Path $projectRoot 'build/windows-vs2022/bin/Release'
$exe = Join-Path $runtime 'HRenderNew.exe'
$sceneFile = if ($Scene -eq 'Historical') { 'waterCaustic.pyscene' } else { 'waterCausticPhysical.pyscene' }
$scenePath = Join-Path $projectRoot "data/HRender/scenes/water-caustic/$sceneFile"
if (!(Test-Path -LiteralPath $exe)) { throw 'Build HRenderNew first.' }
$applicationOptions = @('--no-nrd', '--width', '1920', '--height', '1080', '--scene', $scenePath,
    '--camera-focal-length', '66', '--camera-target-y', '0.990944', '--camera-target-z', '0',
    '--photon-count', [string]$PhotonCount, '--seed', [string]$Seed, '--regenerate-every-frame')
switch ($Mode) {
    'ThesisPort' { $applicationOptions += @('--renderer', 'sspm', '--sampling-mode', '1') }
    'V6LegacyCamera' { $applicationOptions += @('--renderer', 'sspm-v6', '--legacy-camera-sampling', '--v6-aux-cell-bins') }
    default {
        $cameraPolicy = @{Original = '0'; LegacySingle = '1'; NativeSingle = '2'; TransmissionSingle = '3'}[$Mode]
        $applicationOptions += @('--renderer', 'sspm-realtime', '--realtime-mode', '0',
            '--realtime-camera-policy', $cameraPolicy, '--quality-radius-c', '.015', '--quality-radius-g', '.05')
    }
}
if ($FrameLimit -gt 0) { $applicationOptions += @('--frames', [string]$FrameLimit) }
Write-Host "$Mode | $Scene | 1920x1080 | $PhotonCount fresh photons/frame | no NRD or history"
Push-Location $runtime
try { & $exe @applicationOptions; $result = $LASTEXITCODE } finally { Pop-Location }
exit $result
