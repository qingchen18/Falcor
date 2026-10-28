"""Audit P4 GPU evidence and the actual 7x7 gather, without tuning algorithm settings.

Usage: python scripts/validate_sspm.py REPORT.json --captures CAPTURE_DIRECTORY [--expect-lit] [--expect-lifecycle]
The application must produce compact float32 .bin captures; EXR/PNG are presentation files.
"""
from __future__ import annotations

import argparse
from array import array
import json
import math
from pathlib import Path
import sys


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def read_float4(captures: Path, metadata: dict, name: str) -> array:
    info = metadata[name]
    require(info["format"] == "RGBA32Float", f"{name}: expected RGBA32Float, got {info['format']}")
    data = (captures / f"{name}.bin").read_bytes()
    require(len(data) == info["bytes"] == info["width"] * info["height"] * 16, f"{name}: compact byte layout")
    values = array("f")
    values.frombytes(data)
    if sys.byteorder != "little":
        values.byteswap()
    require(all(math.isfinite(v) for v in values), f"{name}: nonfinite GPU output")
    return values


def audit(report_path: Path, capture_directory: Path, expect_lit: bool, expect_lifecycle: bool) -> dict:
    report = json.loads(report_path.read_text(encoding="utf-8-sig"))
    require(report.get("success") is True, "application did not complete successfully")
    stats = report["sspm"]
    require(stats["generatedFrames"] >= 1, "photon generation never executed")
    require(stats["allocatedPhotons"] == stats["analyticPhotons"] + stats["emissivePhotons"], "CPU light allocation accounting")
    require(stats["dispatchedPhotons"] >= stats["allocatedPhotons"], "padded dispatch does not fit allocated photons")
    require(stats["launchedPhotons"] == stats["allocatedPhotons"], "GPU nonempty light slots do not match CPU allocation")
    require(stats["eligiblePhotons"] == stats["causticHits"] + stats["globalHits"], "caustic/global partition")
    require(stats["screenDeposits"] + stats["invalidProjection"] + stats["depthRejected"] <= stats["eligiblePhotons"], "projection/depth accounting")
    if expect_lifecycle:
        require(report.get("lifecycleCompleted") is True, "application lifecycle sequence incomplete")
        require(stats["generatedFrames"] >= 3, "resize/scene/camera sequence did not regenerate photons")
    if expect_lit:
        require(stats["screenDeposits"] > 0, "lit-scene run deposited no visible photons")

    metadata = {row["name"]: row for row in report["captures"]}
    names = ["gPosW", "gPhotonRadiance", "gPhotonRadianceFinal", "gSpecularRadianceHitDist", "gPhotonImage"]
    values = {name: read_float4(capture_directory, metadata, name) for name in names}
    width, height = metadata["gPosW"]["width"], metadata["gPosW"]["height"]
    require(all(metadata[name]["width"] == width and metadata[name]["height"] == height for name in names), "P4 texture sizes differ")
    source = values["gPhotonRadiance"]
    splat = values["gPhotonRadianceFinal"]
    position = values["gPosW"]
    require(all(source[i] >= 0 for i in range(len(source)) if i % 4 != 3), "negative raw photon flux")
    require(all(source[i] == 1.0 for i in range(3, len(source), 4)), "legacy raw photon alpha must be one")
    positive_pixels = sum(any(source[4 * i + c] > 0 for c in range(3)) for i in range(width * height))
    if expect_lit:
        require(positive_pixels > 0, "nonzero deposit count but black raw flux texture")

    # Include every boundary pixel and a reproducible interior sample. Check invalid surface pixels too.
    pixels = set(range(width)) | set(range((height - 1) * width, height * width))
    pixels.update(y * width for y in range(height))
    pixels.update(y * width + width - 1 for y in range(height))
    step = max(1, width * height // 4096)
    pixels.update(range(0, width * height, step))
    maximum_error = 0.0
    for pixel in pixels:
        x, y = pixel % width, pixel // width
        expected = [0.0] * 4
        if position[pixel * 4 + 3] > 0.5:
            for other_y in range(max(0, y - 3), min(height, y + 4)):
                for other_x in range(max(0, x - 3), min(width, x + 4)):
                    base = (other_y * width + other_x) * 4
                    for c in range(4):
                        expected[c] += source[base + c]
        for c in range(4):
            actual = splat[pixel * 4 + c]
            error = abs(actual - expected[c])
            maximum_error = max(maximum_error, error)
            require(error <= 3e-5 * max(1.0, abs(expected[c])), f"7x7 gather mismatch at ({x},{y}), channel {c}")
    return {
        "passed": True,
        "report": str(report_path),
        "resolution": [width, height],
        "positiveFluxPixels": positive_pixels,
        "gatherPixelsChecked": len(pixels),
        "maximumGatherAbsoluteError": maximum_error,
        "statistics": stats,
        "limitations": ["This validates internal P4 contracts, not old/new image parity or final NRD quality.",
                        "CAS float addition can vary by a few ulps with GPU scheduling; fixed seeds are not bit-exact ordering."],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--captures", required=True, type=Path)
    parser.add_argument("--expect-lit", action="store_true")
    parser.add_argument("--expect-lifecycle", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        result = audit(args.report, args.captures, args.expect_lit, args.expect_lifecycle)
    except (KeyError, OSError, ValueError) as error:
        print(f"SSPM validation failed: {error}", file=sys.stderr)
        return 1
    text = json.dumps(result, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
