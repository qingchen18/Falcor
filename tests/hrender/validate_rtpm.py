"""Check P6 runtime evidence; exits nonzero on a failed proof.

The report and raw captures should share a directory, as for analyze_capture.py.
For a mask decomposition, run identical frame count/size/scene/seed/settings,
varying only --caustic-only/--global-only. Compare raw radiance, before NRD.
"""
import argparse
import json
from pathlib import Path

import numpy as np


def report_at(path):
    result = json.loads(path.read_text(encoding="utf-8-sig"))
    assert result["success"], f"Unfinished application run: {path}"
    return result


def image_at(path, report, name):
    item = next(item for item in report["captures"] if item["name"] == name)
    assert item["format"] == "RGBA32Float", (name, item["format"])
    raw = path.parent / (name + ".bin")
    values = np.fromfile(raw, dtype="<f4")
    assert values.nbytes == item["bytes"], f"Capture byte-count mismatch: {raw}"
    values = values.reshape(item["height"], item["width"], 4).astype(np.float64)
    assert np.isfinite(values).all(), f"Nonfinite capture: {raw}"
    return values


def validate(path, expect):
    report = report_at(path)
    stats = report["rtpm"]
    assert report["renderer"] == "rtpm", "Expected actual RTPM execution"
    composition = report.get("composition", {})
    assert composition.get("mode") == "radiance", "RTPM already contains receiver BSDF; reject SSPM albedo-flux composition"
    expected_source = "filteredSpecularRadianceHitDist" if report["denoise"] else "gPhotonImage"
    assert composition.get("fluxSource") == expected_source, ("RTPM radiance consumer", composition, expected_source)
    assert stats["generationCount"] >= 1 and stats["generationAttempts"] >= 1, "Photon generator did not execute"
    assert len(stats["counts"]) == len(stats["capacities"]) == len(stats["dropped"]) == 2
    assert all(n <= report["photonCount"] * 10 for n in stats["counts"]), "Impossible photon-counter value"
    if expect == "overflow":
        assert stats["overflow"] and not stats["valid"], "Overflow was not rejected"
        assert any(stats["dropped"]), "No dropped photon proves an overflow"
        assert all(d == max(0, n - c) for n, c, d in zip(stats["counts"], stats["capacities"], stats["dropped"]))
        assert stats["asBuildCount"] == 0, "An overflowing map reached AS construction"
    else:
        assert stats["valid"] and not stats["overflow"] and not any(stats["dropped"]), "Invalid photon map"
        assert all(n <= c for n, c in zip(stats["counts"], stats["capacities"])), "AS count exceeds storage"
        assert stats["asBuildCount"] == stats["generationCount"], "Successful generation was not built exactly once"
        if expect == "empty":
            assert stats["counts"] == [0, 0] and stats["noLights"], "No-light case was not exercised"
        else:
            assert all(n > 0 for n in stats["counts"]), "Both caustic and global maps must be exercised"
            assert stats["emittedPhotons"] > 0 and not stats["noLights"]
    summary = {"passed": True, "expect": expect, "report": str(path), "statistics": stats}
    if report.get("captures"):
        captures = {name: image_at(path, report, name) for name in
                    ["gPhotonImage", "gSpecularRadianceHitDist", "finalOutput"]}
        assert all(np.all(image[..., :3] >= -1e-7) for image in captures.values()), "Negative radiance"
        if expect in ("overflow", "empty"):
            assert not np.any(captures["gPhotonImage"][..., :3]), "Rejected/empty map retained stale RGB"
            assert not np.any(captures["gSpecularRadianceHitDist"][..., :3]), "Rejected/empty map retained stale raw gather"
        else:
            assert np.any(captures["gSpecularRadianceHitDist"][..., :3] > 0), "Gather produced no photon radiance"
            assert np.any(captures["finalOutput"][..., :3] > 0), "Final shading remained black despite a nonempty gather"
        summary["captureFinite"] = True
        summary["rawRadianceSum"] = float(captures["gSpecularRadianceHitDist"][..., :3].sum())
        summary["finalRadianceSum"] = float(captures["finalOutput"][..., :3].sum())
    return summary


def decompose(paths):
    reports = [report_at(path) for path in paths]
    for key in ["width", "height", "frames", "seed", "samplingMode", "photonCount", "camera"]:
        assert reports[0][key] == reports[1][key] == reports[2][key], f"Mask runs differ in {key}"
    for report in reports:
        assert report["rtpm"]["valid"] and not report["rtpm"]["overflow"]
    assert reports[0]["rtpm"]["counts"] == reports[1]["rtpm"]["counts"] == reports[2]["rtpm"]["counts"], "Emission changed between mask runs"
    both, caustic, global_ = [image_at(path, report, "gSpecularRadianceHitDist")[..., :3]
                             for path, report in zip(paths, reports)]
    expected = caustic + global_
    difference = np.abs(both - expected)
    # Different AS traversal may sum positive float32 contributions in a different order.
    assert np.all(difference <= 2e-5 + np.abs(expected) * 8e-5), ("Photon-mask decomposition", float(difference.max()))
    assert caustic.sum() > 0 and global_.sum() > 0, "A class mask had no observable contribution"
    return {"passed": True, "maxAbsoluteError": float(difference.max()),
            "sumRGB": [float(x.sum()) for x in [both, caustic, global_]], "reports": list(map(str, paths))}


def probe(path):
    report = report_at(path)
    result = report["photonAsProbe"]
    assert result["passed"] and result["overflowRejected"], "AS probe or overflow preservation failed"
    assert len(result["cases"]) == 6 and all(case["passed"] for case in result["cases"]), "Incomplete AS probe"
    return {"passed": True, "cases": [case["name"] for case in result["cases"]]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path, nargs="?")
    parser.add_argument("--expect", choices=["normal", "empty", "overflow"], default="normal")
    parser.add_argument("--as-probe", type=Path)
    parser.add_argument("--mask-decomposition", type=Path, nargs=3, metavar=("BOTH", "CAUSTIC", "GLOBAL"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = {}
    if args.report: result["runtime"] = validate(args.report, args.expect)
    if args.as_probe: result["asProbe"] = probe(args.as_probe)
    if args.mask_decomposition: result["maskDecomposition"] = decompose(args.mask_decomposition)
    assert result, "Select at least one runtime, AS probe or mask decomposition"
    result["passed"] = True
    text = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.output: args.output.write_text(text, encoding="utf-8")
    print(text, end="")


if __name__ == "__main__":
    main()
