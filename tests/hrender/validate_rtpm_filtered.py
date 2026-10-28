"""Prove the accepted default RTPM run used the filtered pipeline and legacy NRD overrides."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
from analyze_capture import read_captures
from validate_rtpm import validate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--small", action="store_true", help="Accept the targeted 65,536-photon 320x200 12-frame proof")
    args = parser.parse_args()
    result = validate(args.report, "normal")
    report, images = read_captures(args.report)
    assert report["denoise"] and report["frames"] == (12 if args.small else 32)
    assert (report["width"], report["height"], report["photonCount"]) == ((320, 200, 65536) if args.small else (1322, 1362, 3000000))
    assert report["nrdHistoryResets"] == 1, "Static run repeatedly reset NRD history"
    assert report["rtpm"]["generationCount"] == report["rtpm"]["asBuildCount"] == 1, "Static run repeated photon/AS generation"
    properties = report["nrdProperties"]
    assert properties["enabled"] and properties["method"] == "RelaxDiffuseSpecular" and not properties["worldSpaceMotion"]
    expected = {"specularPrepassBlurRadius": 50., "disocclusionFixMaxRadius": 2.,
                "atrousIterationNum": 3, "depthThreshold": .01, "disocclusionThreshold": .01}
    for name, value in expected.items():
        assert math.isclose(properties[name], value, rel_tol=1e-6, abs_tol=1e-7), (name, properties[name], value)
    raw = images["gSpecularRadianceHitDist"][..., :3]
    filtered = images["filteredSpecularRadianceHitDist"][..., :3]
    bypass = raw.astype(np.float16).astype(np.float64)
    difference = np.abs(filtered - bypass)
    assert np.any(filtered > 0) and difference.max() > 1e-4, "Filtered output equals a bypass copy"
    result["nrd"] = {"passed": True, "historyResets": report["nrdHistoryResets"], "properties": properties,
                     "maxDifferenceFromHalfPrecisionBypass": float(difference.max()),
                     "meanAbsoluteDifferenceFromHalfPrecisionBypass": float(difference.mean())}
    target = args.report.parent / "filtered-validator.json"
    target.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"passed": True, "report": str(target), "nrd": result["nrd"]}, indent=2))


if __name__ == "__main__":
    main()
