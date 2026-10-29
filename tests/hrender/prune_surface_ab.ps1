[CmdletBinding()]
param([string]$Root = 'E:/HRenderResults/SSPM-AB-20261029', [switch]$Final)
$ErrorActionPreference = 'Stop'
$resolvedRoot = (Resolve-Path -LiteralPath $Root).Path.TrimEnd('\')
if ($resolvedRoot -ne 'E:\HRenderResults\SSPM-AB-20261029') { throw 'Unexpected evidence root.' }
$manifestPath = Join-Path $resolvedRoot $(if ($Final) {'final-cleanup.json'} else {'intermediate-cleanup.json'})
if (Test-Path -LiteralPath $manifestPath) { throw 'Cleanup manifest already exists.' }
$keepHdr = @('before-water','before-thin','b-final-water','b-final-water-reference','b-final-thin',
    'b-final-arrival-flat','b-final-arrival-bent','b-final-arrival-coupled','b-final-plane','b-final-tessellated',
    'b-extras-seed2112-surface0','b-extras-seed2112-surface4','b-extras-seed4099-surface0','b-extras-seed4099-surface4')
$keepPng = @('before-water','before-thin','a-smoke-mode1','b-smoke-water-independent',
    'b-extras-near-surface0','b-extras-near-surface4','b-extras-far-surface0','b-extras-far-surface4',
    'b-extras-light-step','b-extras-water-step')
$targets = @(Get-ChildItem -LiteralPath $resolvedRoot -File -Recurse | Where-Object {
    if ($Final) {
        ($_.Extension -eq '.exr' -and $_.Directory.Name -notin $keepHdr) -or $_.Extension -eq '.bin' -or
        ($_.Extension -eq '.png' -and $_.Directory.Name -notin $keepPng -and
            $_.Directory.Name -notmatch '^b-final-' -and $_.Directory.Name -ne 'final')
    } else {
        $_.Directory.Name -match '^b-(smoke|layered|cached|halo|diagnostic|priority)' -and $_.Extension -in @('.exr','.bin')
    }
})
$entries = @()
foreach ($item in $targets) {
    $absolute = [System.IO.Path]::GetFullPath($item.FullName)
    if (!$absolute.StartsWith($resolvedRoot + '\', [System.StringComparison]::OrdinalIgnoreCase)) { throw 'Out-of-root target.' }
    if ($item.Attributes -band [System.IO.FileAttributes]::ReparsePoint) { throw 'Refuse link target.' }
    $entries += [pscustomobject]@{path=$absolute; bytes=$item.Length; sha256=(Get-FileHash -LiteralPath $absolute -Algorithm SHA256).Hash}
}
$entries | ConvertTo-Json -Depth 4 | Set-Content -LiteralPath $manifestPath -Encoding utf8NoBOM
foreach ($entry in $entries) { Remove-Item -LiteralPath $entry.path -Force }
$left = @(Get-ChildItem -LiteralPath $resolvedRoot -File -Recurse)
[pscustomobject]@{deletedFiles=$entries.Count; releasedMiB=[math]::Round(($entries | Measure-Object bytes -Sum).Sum/1MB,2);
    retainedMiB=[math]::Round(($left | Measure-Object Length -Sum).Sum/1MB,2)} | ConvertTo-Json
