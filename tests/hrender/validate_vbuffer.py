"""Validate P3 GPU counters and raw per-pixel capture contracts.

python tests/hrender/validate_vbuffer.py result.json --capture-dir <directory>
Add --receiver-test for VBufferPMTest.pyscene (requires glass and mirror events).
"""
from array import array
import argparse
import json
import math
from pathlib import Path
import sys


def floats(path, count):
    values = array("f")
    data = path.read_bytes()
    assert len(data) == count * 4, f"{path.name}: {len(data)} bytes, expected {count * 4}"
    values.frombytes(data)
    if sys.byteorder != "little":
        values.byteswap()
    assert all(math.isfinite(x) for x in values), f"{path.name}: nonfinite capture"
    return values


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("report", type=Path)
    parser.add_argument("--capture-dir", type=Path)
    parser.add_argument("--receiver-test", action="store_true")
    args = parser.parse_args()
    report = json.loads(args.report.read_text(encoding="utf-8-sig"))
    assert report["success"], "Application run did not finish successfully"
    stats = report.get("vbuffer", report.get("vbufferPM"))
    assert stats is not None, "No VBufferPM GPU statistics"
    width, height = report["width"], report["height"]
    pixels = width * height
    assert stats["nonfinite"] == 0, "Nonfinite VBuffer paths"
    assert 0 < stats["terminalHits"] <= pixels, "Missing/invalid first-rough receiver hits"
    assert 0 <= stats["depthHits"] <= pixels, "Invalid straight receiver depth hit count"
    assert stats["terminalHits"] + stats["misses"] + stats["rejectedSamples"] + stats["maxDepth"] == pixels, "Path termination accounting"
    if args.receiver_test:
        assert stats["transmissionEvents"] > 0, "Glass was not traversed"
        assert stats["reflectionEvents"] > 0, "Mirror was not traversed"
        assert stats["depthHits"] > 0, "No straight receiver depth"
    capture = args.capture_dir or args.report.parent
    details = {}
    if (capture / "gPosW.bin").is_file():
        position = floats(capture / "gPosW.bin", pixels * 4)
        path = floats(capture / "gPathInfo.bin", pixels * 4)
        normal = floats(capture / "gNormalWRoughnessMaterialID.bin", pixels * 4)
        albedo_depth = floats(capture / "gDiffuseRadianceHitDist.bin", pixels * 4)
        depth = floats(capture / "gLinDepth.bin", pixels)
        throughput = floats(capture / "gThp.bin", pixels * 4)
        floats(capture / "gMVec.bin", pixels * 2)
        straight = floats(capture / "gDiffuseDepth.bin", pixels * 4)
        hits = transmitted = multiple = 0
        for pixel in range(pixels):
            offset = pixel * 4
            if position[offset + 3] == 0:
                continue
            hits += 1
            assert position[offset + 3] == 1, "Position mask is not binary"
            segments, distance, transmissions, _ = path[offset:offset + 4]
            assert segments >= 1 and segments == int(segments), "Invalid terminal segment count"
            assert distance > 0 and transmissions >= 0, "Invalid path length/transmission metadata"
            assert 0 <= normal[offset] <= 1 and 0 <= normal[offset + 1] <= 1, "NRD oct-normal encoding"
            assert 0.5 < normal[offset + 2] <= 1.001, "Recorded surface was not rough"
            assert abs(depth[pixel] - albedo_depth[offset + 3]) <= 1e-5, "NRD viewZ channel disagreement"
            assert all(x >= 0 for x in throughput[offset:offset + 3]), "Negative throughput"
            transmitted += transmissions > 0
            multiple += segments > 1
        assert hits == stats["terminalHits"], "GPU hit counter differs from actual position mask"
        if args.receiver_test:
            assert transmitted > 0 and multiple > 0, "No receiver reached after glass transport"
        details = {"capturedHits": hits, "receiversAfterTransmission": transmitted, "multiSegmentReceivers": multiple,
                   "captureFinite": True, "straightDepthFinite": all(math.isfinite(x) for x in straight)}
    elif args.capture_dir:
        raise AssertionError(f"No GPU raw captures under {capture}")
    print(json.dumps({"passed": True, "samplingMode": report.get("samplingMode"), "statistics": stats, **details}, indent=2))


if __name__ == "__main__":
    main()
