"""Measure NRD history after a camera translation, with matched raw inputs.

A: warm original camera 32 frames, move before frame 33, then hold still.
B: cold start with the same translated camera. C: same as B with NRD disabled.
Capture A frames 32,33,34,36,40,48,64 and B/C frames 1,2,4,8,16,32.

The input-comparability/finite gate is a test; output error curves are evidence,
not a claim that every temporal difference is an artifact or an invented image
quality pass threshold. Scene time, sampling mode, photon budget and seed match.
"""
from array import array
import argparse
import json
import math
from pathlib import Path
import sys

CHANNELS = {"gPosW": 4, "gLinDepth": 1, "gNormalWRoughnessMaterialID": 4,
            "gDiffuseRadianceHitDist": 4, "gThp": 4, "gSpecularRadianceHitDist": 4,
            "gMVec": 2, "finalOutput": 4}
GEOMETRY = ("gPosW", "gLinDepth", "gNormalWRoughnessMaterialID", "gDiffuseRadianceHitDist", "gThp")


def capture(root, frame):
    path = root / ("frame-" + str(frame))
    report = json.loads((path / "result.json").read_text(encoding="utf-8-sig"))
    assert report["success"], f"Unsuccessful snapshot: {path}"
    pixels = report["width"] * report["height"]
    channels = {}
    for name, components in CHANNELS.items():
        data = (path / (name + ".bin")).read_bytes()
        assert len(data) == pixels * components * 4, f"Wrong capture layout: {path}/{name}"
        values = array("f")
        values.frombytes(data)
        if sys.byteorder != "little":
            values.byteswap()
        assert all(math.isfinite(x) for x in values), f"Nonfinite capture: {path}/{name}"
        channels[name] = values
    # A black-output integration failure must not produce a vacuous zero-error
    # temporal 'success' when the raw lit receiver inputs have positive energy.
    candidate_energy = output_energy = 0.0
    for pixel in range(pixels):
        offset = pixel * 4
        if channels["gPosW"][offset + 3] > 0.5 and 0 < channels["gLinDepth"][pixel] < 10000:
            for component in range(3):
                candidate_energy += abs(channels["gDiffuseRadianceHitDist"][offset + component] *
                                        channels["gSpecularRadianceHitDist"][offset + component])
                output_energy += abs(channels["finalOutput"][offset + component])
    assert candidate_energy <= 1e-12 or output_energy > 1e-12, f"Black final output despite positive raw albedo/flux: {path}"
    return {"report": report, "channels": channels, "path": str(path)}


def scalar_difference(a, b, components, selected_components=None):
    assert len(a) == len(b)
    used = tuple(range(components)) if selected_components is None else selected_components
    maximum = squared = reference_squared = 0.0
    count = 0
    for offset in range(0, len(a), components):
        for component in used:
            delta = a[offset + component] - b[offset + component]
            maximum = max(maximum, abs(delta))
            squared += delta * delta
            reference_squared += b[offset + component] * b[offset + component]
            count += 1
    rmse = math.sqrt(squared / max(count, 1))
    reference_rms = math.sqrt(reference_squared / max(count, 1))
    return {"rmse": rmse, "normalizedRmse": rmse / max(reference_rms, 1e-8),
            "maxAbsolute": maximum, "referenceRms": reference_rms}


def input_comparison(a, b, first_moved_frame=False):
    ra, rb = a["report"], b["report"]
    failures = []
    for key in ("width", "height", "renderer", "seed", "photonCount", "samplingMode"):
        if ra[key] != rb[key]:
            failures.append("configuration: " + key)
    if max(abs(x - y) for x, y in zip(ra["camera"]["position"], rb["camera"]["position"])) > 1e-5:
        failures.append("camera position")
    if abs(ra["camera"]["focalLength"] - rb["camera"]["focalLength"]) > 1e-6:
        failures.append("camera focal length")
    if receiver_mask(a) != receiver_mask(b):
        failures.append("receiver masks differ")
    comparisons = {}
    for name in GEOMETRY + ("gSpecularRadianceHitDist", "gMVec"):
        selected = (0, 1, 2) if CHANNELS[name] == 4 else None
        values = scalar_difference(a["channels"][name], b["channels"][name], CHANNELS[name], selected)
        comparisons[name] = values
        if name == "gMVec" and first_moved_frame:
            values["expectedFirstFrameHistoryDifference"] = True
            continue
        if name == "gSpecularRadianceHitDist":
            # Atomic float accumulation order can differ while sampling inputs
            # match. Require small image-relative error and peak-relative drift.
            scale = max(max(abs(x) for index, x in enumerate(b["channels"][name]) if index % 4 < 3), 1e-8)
            if values["normalizedRmse"] > 1e-4 or values["maxAbsolute"] / scale > 1e-3:
                failures.append("raw flux differs")
        elif name == "gMVec":
            if values["maxAbsolute"] > 2e-5:
                failures.append("static motion vectors differ")
        elif values["maxAbsolute"] > 1e-4:
            failures.append("geometry/material input: " + name)
    return {"comparable": not failures, "failures": failures, "channels": comparisons}


def receiver_mask(current):
    p = current["channels"]["gPosW"]
    z = current["channels"]["gLinDepth"]
    return [p[i * 4 + 3] > 0.5 and 0 < depth < 10000 for i, depth in enumerate(z)]


def region_masks(current, before_move=None):
    valid = receiver_mask(current)
    width, height = current["report"]["width"], current["report"]["height"]
    depth = current["channels"]["gLinDepth"]
    edges = [False] * len(valid)
    for y in range(height):
        for x in range(width):
            i = y * width + x
            if not valid[i]:
                continue
            neighbors = []
            if x: neighbors.append(i - 1)
            if x + 1 < width: neighbors.append(i + 1)
            if y: neighbors.append(i - width)
            if y + 1 < height: neighbors.append(i + width)
            edges[i] = any(not valid[j] or abs(depth[i] - depth[j]) > max(0.02, abs(depth[i]) * 0.02) for j in neighbors)
    masks = {"receiver": valid, "geometryEdgeProxy": edges}
    if before_move is not None:
        old = receiver_mask(before_move)
        old_depth = before_move["channels"]["gLinDepth"]
        # Same-screen-pixel coverage/depth change is a region proxy, not exact
        # refractive disocclusion or ground-truth reprojection correspondence.
        masks["changedScreenRegionProxy"] = [ok and (not old[i] or abs(depth[i] - old_depth[i]) > max(0.02, abs(depth[i]) * 0.02))
                                             for i, ok in enumerate(valid)]
    return masks


def image_metrics(actual, reference, mask):
    errors = []
    squared = reference_squared = 0.0
    absolute = 0.0
    pixels = sum(mask)
    for i, selected in enumerate(mask):
        if not selected:
            continue
        for component in range(3):
            offset = i * 4 + component
            delta = abs(actual[offset] - reference[offset])
            absolute += delta
            squared += delta * delta
            reference_squared += reference[offset] * reference[offset]
            errors.append(delta)
    errors.sort()
    count = max(pixels * 3, 1)
    rmse = math.sqrt(squared / count)
    reference_rms = math.sqrt(reference_squared / count)
    return {"pixels": pixels, "mae": absolute / count, "rmse": rmse,
            "normalizedRmse": rmse / max(reference_rms, 1e-8),
            "p95Absolute": errors[min(int(len(errors) * 0.95), len(errors) - 1)] if errors else 0,
            "peakAbsolute": errors[-1] if errors else 0, "referenceRms": reference_rms}


def compare_outputs(a, b, masks):
    return {name: image_metrics(a["channels"]["finalOutput"], b["channels"]["finalOutput"], mask)
            for name, mask in masks.items()}


def temporal_contract(current, camera_moved=False, require_nrd=True):
    """Reject silent history cuts and static refractive motion-vector bias."""
    resets = current["report"].get("nrdHistoryResets")
    motion_maximum = max(map(abs, current["channels"]["gMVec"]))
    failures = []
    if require_nrd and resets != 1:
        failures.append("NRD history reset count must remain one")
    if not camera_moved and motion_maximum > 2e-5:
        failures.append("static motion vector has an absolute bias")
    return {"passed": not failures, "failures": failures,
            "nrdHistoryResets": resets, "motionMaxAbsolute": motion_maximum,
            "cameraMovedThisFrame": camera_moved}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--a", type=Path, required=True, help="Warm, move, then hold")
    parser.add_argument("--b", type=Path, required=True, help="Cold translated camera, NRD on")
    parser.add_argument("--c", type=Path, required=True, help="Cold translated camera, NRD off")
    parser.add_argument("--warmup", type=int, default=32)
    parser.add_argument("--frames", default="1,2,4,8,16,32")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    frames = [int(x) for x in args.frames.split(",")]
    reference = capture(args.b, max(frames))
    before = capture(args.a, args.warmup)
    first_b = capture(args.b, frames[0])
    masks = region_masks(first_b, before)
    output = {"experiment": "NRD warm-camera translation vs cold translated camera",
              "qualityClaim": "Measured convergence differences; no automatic perceptual quality threshold",
              "steadyReferenceFrame": max(frames), "changedRegionIsProxy": True,
              "warmupContract": temporal_contract(before), "samples": []}
    all_comparable = True
    all_temporal_contracts = output["warmupContract"]["passed"]
    for n in frames:
        a, b, c = capture(args.a, args.warmup + n), capture(args.b, n), capture(args.c, n)
        assert a["report"]["denoise"] and b["report"]["denoise"] and not c["report"]["denoise"]
        ab = input_comparison(a, b, n == frames[0])
        bc = input_comparison(b, c)
        contracts = {"warm": temporal_contract(a, camera_moved=n == frames[0]),
                     "cold": temporal_contract(b), "noNrd": temporal_contract(c, require_nrd=False)}
        all_comparable &= ab["comparable"] and bc["comparable"]
        all_temporal_contracts &= all(value["passed"] for value in contracts.values())
        output["samples"].append({"postMoveFrame": n, "warmFrame": args.warmup + n,
            "temporalContracts": contracts,
            "warmVsColdInputs": ab, "coldVsNoNrdInputs": bc,
            "warmVsColdSameFrame": compare_outputs(a, b, masks),
            "warmVsSteadyCold": compare_outputs(a, reference, masks),
            "coldVsSteadyCold": compare_outputs(b, reference, masks),
            "coldVsNoNrd": compare_outputs(b, c, masks)})
    output["passed"] = bool(all_comparable and all_temporal_contracts)
    output["inputsComparable"] = bool(all_comparable)
    output["temporalContractsPassed"] = bool(all_temporal_contracts)
    output["interpretation"] = ("Inputs and temporal contracts pass frozen tolerances; error curves can be interpreted as NRD history/convergence differences."
                                if output["passed"] else "Input mismatch, a silent history cut or static motion bias prevents accepting this temporal comparison. Inspect per-channel and temporal failures.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"passed": output["passed"], "output": str(args.output), "samples": [
        {"postMoveFrame": x["postMoveFrame"], "inputsComparable": x["warmVsColdInputs"]["comparable"],
         "receiverNrmseToColdSameFrame": x["warmVsColdSameFrame"]["receiver"]["normalizedRmse"],
         "receiverNrmseToColdSteady": x["warmVsSteadyCold"]["receiver"]["normalizedRmse"]} for x in output["samples"]]}, indent=2))
    return 0 if output["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
