"""Freeze observed legacy variation first; then diagnose new linear GPU captures.

No threshold is estimated from a new render. Three historical runs describe
observed variation only, not a confidence interval or an equivalence gate.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gzip
import hashlib
import itertools
import json
from pathlib import Path
import re

import numpy as np

CHANNELS = ("gPhotonRadiance", "gDiffuseRadianceHitDist", "gSpecularRadianceHitDist", "finalOutput")
CASES = ("static-on-1", "static-on-2", "static-on-3")
FRAME = "frame-32"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def write_json(path, value, exclusive=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x" if exclusive else "w", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def decode(raw, item):
    fmt = item["format"]
    require("Float" in fmt, f"Unsupported capture type: {fmt}")
    channels = 4 if fmt.startswith("RGBA") else 3 if fmt.startswith("RGB") else 2 if fmt.startswith("RG") else 1
    dtype = "<f2" if "16Float" in fmt else "<f4"
    width, height = int(item["width"]), int(item["height"])
    require(len(raw) == int(item["bytes"]), f"Capture byte count mismatch for {item['name']}")
    image = np.frombuffer(raw, dtype=dtype).reshape(height, width, channels)
    require(np.isfinite(image).all(), f"Nonfinite source data: {item['name']}")
    return image


def legacy_image(root, source, name):
    item = next(row for row in source["metrics"] if row["frame"] == FRAME and row["name"] == name)
    raw = gzip.decompress((root / item["storedFile"]).read_bytes())
    require(digest(raw) == item["sha256"], f"Frozen legacy hash mismatch: {item['storedFile']}")
    return decode(raw, item), item


def statistics(image, roi=None):
    color = image[..., :3].astype(np.float64)
    selected = color if roi is None else color[roi]
    count = int(np.prod(selected.shape[:-1]))
    return {"pixels": count, "rgbMean": selected.mean(axis=tuple(range(selected.ndim - 1))).tolist() if count else [0., 0., 0.],
            "rgbEnergy": selected.sum(axis=tuple(range(selected.ndim - 1))).tolist() if count else [0., 0., 0.],
            "rgbMin": float(selected.min()) if count else 0., "rgbMax": float(selected.max()) if count else 0.,
            "nonzeroRgbPixels": int(np.count_nonzero(np.any(selected != 0, axis=-1)))}


def errors(a, b, roi=None):
    delta = a[..., :3].astype(np.float64) - b[..., :3].astype(np.float64)
    if roi is not None:
        delta = delta[roi]
    return {"rgbRmse": float(np.sqrt(np.mean(delta * delta))) if delta.size else 0.,
            "rgbMae": float(np.abs(delta).mean()) if delta.size else 0.,
            "rgbMaxAbsolute": float(np.abs(delta).max()) if delta.size else 0.}


def observed_summary(rows, key):
    values = np.asarray([row[key] for row in rows], dtype=np.float64)
    return {"min": values.min(axis=0).tolist(), "max": values.max(axis=0).tolist(),
            "range": np.ptp(values, axis=0).tolist(), "sampleVarianceDdof1": values.var(axis=0, ddof=1).tolist(),
            "sampleStdDdof1": values.std(axis=0, ddof=1).tolist()}


def legacy_coverage(old_root):
    files = {
        "header": old_root / "HRender/RenderPasses/ShadingPass/ShadingPass.h",
        "cpp": old_root / "HRender/RenderPasses/ShadingPass/ShadingPass.cpp",
        "shader": old_root / "HRender/RenderPasses/ShadingPass/finalShading.3d.slang",
        "start": old_root / "HRender/Start.cpp",
        "fullscreen": old_root / "HRender/DxrTutorSharedUtils/FullscreenLaunch.cpp",
    }
    texts = {key: path.read_text(encoding="utf-8-sig") for key, path in files.items()}
    size = re.search(r"uint2\s+mScreenDim\s*=\s*\{\s*(\d+)\s*,\s*(\d+)\s*\}", texts["header"])
    require(size is not None, "Cannot verify legacy shading framebuffer dimensions")
    require(re.search(r"Fbo::create2D\(mScreenDim\.x,\s*mScreenDim\.y", texts["cpp"]), "Legacy FBO creation changed")
    require("gOutput[ipos]" in texts["shader"] and "int2(fragCoord.xy)" in texts["shader"], "Legacy pixel-addressing evidence changed")
    require("mpPass->execute(pRenderContext, pTargetFbo)" in texts["fullscreen"], "Legacy fullscreen wrapper changed")
    evidence = []
    needles = {"header": "uint2 mScreenDim", "cpp": "Fbo::create2D", "shader": "gOutput[ipos]", "start": "config.windowDesc.height", "fullscreen": "mpPass->execute"}
    for key, path in files.items():
        lines = texts[key].splitlines()
        for line, text in enumerate(lines, 1):
            if needles[key] in text and not text.strip().startswith("//"):
                evidence.append({"path": str(path), "line": line, "text": text.strip(), "sha256": digest(path.read_bytes())})
                break
    return {"framebufferWidth": int(size[1]), "framebufferHeight": int(size[2]), "evidence": evidence,
            "meaning": "FBO raster coverage differs from UAV size. Storage is not transposed. Only the coverage intersection has the same spatial write domain."}


def freeze(root, old_root, output):
    output = output.resolve()
    require(not output.exists(), f"Refusing to overwrite frozen observations: {output}")
    sources = []
    source_records = []
    for case in CASES:
        path = root / "docs/migration/baseline" / (case + ".json")
        source = read_json(path)
        require(source["completed32Frames"] and source["algorithm"] == "SSPM" and source["nrdEnabled"], f"Wrong baseline case: {case}")
        sources.append(source)
        source_records.append({"case": case, "metadata": str(path), "metadataSha256": digest(path.read_bytes()), "seed": source["seed"]})
    masks = []
    for source in sources:
        image, _ = legacy_image(root, source, "gPosW")
        masks.append(image[..., 3] > .5)
    shape = masks[0].shape
    require(all(mask.shape == shape for mask in masks), "Legacy baseline dimensions differ")
    roi = np.logical_and.reduce(masks)
    require(roi.any(), "Frozen common terminal-surface ROI is empty")
    roi_bytes = np.packbits(roi.reshape(-1)).tobytes()
    roi_path = output.with_name(output.stem + "-common-roi.bin.gz")
    require(not roi_path.exists(), f"Refusing to overwrite ROI: {roi_path}")
    roi_path.parent.mkdir(parents=True, exist_ok=True)
    with roi_path.open("xb") as stream:
        stream.write(gzip.compress(roi_bytes, mtime=0))
    coverage = legacy_coverage(old_root)
    intersection = np.zeros(shape, dtype=bool)
    intersection[:min(shape[0], coverage["framebufferHeight"]), :min(shape[1], coverage["framebufferWidth"])] = True
    ys, xs = np.nonzero(roi)
    result = {
        "protocolVersion": 1, "createdUtc": datetime.now(timezone.utc).isoformat(), "frame": FRAME,
        "thresholdFrozenFromBaseline": "observed", "newReportRead": False,
        "interpretation": "Three observed historical runs only. No confidence interval, no safety factor, no inferred equivalence gate.",
        "sources": source_records, "roi": {"policy": "intersection of gPosW.w > 0.5 across all three legacy runs", "pixels": int(roi.sum()),
            "shape": list(shape), "boundingBoxXYWH": [int(xs.min()), int(ys.min()), int(xs.max()-xs.min()+1), int(ys.max()-ys.min()+1)],
            "packedFile": str(roi_path), "uncompressedSha256": digest(roi_bytes)},
        "legacyFinalOutputCoverage": coverage, "channels": {},
    }
    for name in CHANNELS:
        images_and_items = [legacy_image(root, source, name) for source in sources]
        images = [item[0] for item in images_and_items]
        require(all(image.shape == images[0].shape for image in images), f"Legacy channel shape mismatch: {name}")
        metrics = [{"case": case, "fullFrame": statistics(image), "terminalRoi": statistics(image, roi),
                    "namedCoverageIntersectionRoi": statistics(image, intersection), "sha256": item["sha256"], "storedFile": item["storedFile"]}
                   for case, image, (_, item) in zip(CASES, images, images_and_items)]
        pairs = []
        for i, j in itertools.combinations(range(3), 2):
            pair = {"a": CASES[i], "b": CASES[j], "terminalRoi": errors(images[i], images[j], roi),
                    "namedCoverageIntersectionRoi": errors(images[i], images[j], intersection)}
            if name != "finalOutput":
                pair["fullFrame"] = errors(images[i], images[j])
            pairs.append(pair)
        domain = "namedCoverageIntersectionRoi" if name == "finalOutput" else "fullFrame"
        result["channels"][name] = {
            "shape": list(images[0].shape), "format": images_and_items[0][1]["format"], "runs": metrics, "pairwise": pairs,
            "fullFrameSpatialComparable": name != "finalOutput",
            "observedRgbMeans": observed_summary([row["fullFrame"] for row in metrics], "rgbMean"),
            "observedTerminalRoiEnergy": observed_summary([row["terminalRoi"] for row in metrics], "rgbEnergy"),
            "observedCoverageIntersectionEnergy": observed_summary([row["namedCoverageIntersectionRoi"] for row in metrics], "rgbEnergy"),
            "observedMaximumPairwiseError": {"domain": domain, **{key: max(pair[domain][key] for pair in pairs) for key in ("rgbRmse", "rgbMae", "rgbMaxAbsolute")}},
        }
    write_json(output, result, exclusive=True)
    return result


def read_frozen(root, frozen_path):
    frozen = read_json(frozen_path)
    for item in frozen["sources"]:
        require(digest(Path(item["metadata"]).read_bytes()) == item["metadataSha256"], "Legacy metadata changed after freezing")
    raw = gzip.decompress(Path(frozen["roi"]["packedFile"]).read_bytes())
    require(digest(raw) == frozen["roi"]["uncompressedSha256"], "Frozen ROI hash mismatch")
    pixels = int(np.prod(frozen["roi"]["shape"]))
    roi = np.unpackbits(np.frombuffer(raw, dtype=np.uint8))[:pixels].astype(bool).reshape(frozen["roi"]["shape"])
    return frozen, roi


def fixed_preview(rgb):
    linear = np.maximum(rgb[..., :3], 0.).astype(np.float64)
    mapped = linear / (1. + linear)
    srgb = np.where(mapped <= .0031308, mapped * 12.92, 1.055 * mapped ** (1./2.4) - .055)
    return np.round(np.clip(srgb, 0., 1.) * 255.).astype(np.uint8)


def make_panel(old, new, path, label):
    from PIL import Image, ImageDraw
    difference = np.abs(old[..., :3].astype(np.float64) - new[..., :3].astype(np.float64))
    pictures = [fixed_preview(old), fixed_preview(new), fixed_preview(difference)]
    height, width = old.shape[:2]
    canvas = Image.new("RGB", (width * 3, height + 36), "white")
    drawing = ImageDraw.Draw(canvas)
    for i, (picture, title) in enumerate(zip(pictures, ("Legacy run 1", "Falcor 9", "Absolute linear RGB difference"))):
        canvas.paste(Image.fromarray(picture), (i * width, 36))
        drawing.text((i * width + 8, 4), title, fill="black")
    drawing.text((8, 20), label + "; fixed Reinhard + sRGB; no exposure adjustment", fill="black")
    canvas.save(path)


def compare(root, frozen_path, new_report, captures, output, panels):
    # Verify the pre-existing baseline observations before opening the new report.
    frozen, roi = read_frozen(root, frozen_path)
    report = read_json(new_report)
    require(report.get("success") is True, "New application run did not complete")
    metadata = {item["name"]: item for item in report["captures"]}
    coverage = frozen["legacyFinalOutputCoverage"]
    intersection = np.zeros(roi.shape, dtype=bool)
    ih = min(roi.shape[0], coverage["framebufferHeight"])
    iw = min(roi.shape[1], coverage["framebufferWidth"])
    intersection[:ih, :iw] = True
    result = {"purpose": "diagnostic old/new comparison; no post-hoc thresholds or image tuning", "thresholdFrozenFromBaseline": "observed",
              "frozenObservationFile": str(frozen_path), "frozenObservationSha256": digest(Path(frozen_path).read_bytes()),
              "newReport": str(new_report), "newFrames": report["frames"], "newSamplingMode": report.get("samplingMode"),
              "newSeed": report.get("seed"), "algorithmEquivalenceClaim": False, "strictRegressionGate": "not_defined",
              "sourceConfiguration": {"legacyFrame": FRAME, "legacyNrdEnabled": True, "newNrdEnabled": report.get("denoise"),
                  "newScene": report.get("scene"), "newCamera": report.get("camera"), "newPhotonCount": report.get("photonCount"),
                  "newActualNrdProperties": report.get("nrdProperties", report.get("actualnrdProperties", report.get("actualNrdProperties"))),
                  "legacySeeds": [source["seed"] for source in frozen["sources"]]},
              "limitations": ["Three legacy runs are an observed range, not a confidence interval.",
                  "Legacy time-seeded RNG and racy float accumulation differ from explicit seeded, CAS accumulation.",
                  "The finalOutput legacy FBO is width/height-swapped relative to the UAV. No transpose or resampling is performed.",
                  "Full-frame finalOutput spatial errors are omitted; only the named coverage intersection is diagnosed."], "channels": {}}
    common_geometry = None
    if "gPosW" in metadata:
        old_position, _ = legacy_image(root, read_json(frozen["sources"][0]["metadata"]), "gPosW")
        new_position = decode((captures / "gPosW.bin").read_bytes(), metadata["gPosW"])
        if old_position.shape == new_position.shape:
            old_mask = old_position[..., 3] > .5
            new_mask = new_position[..., 3] > .5
            common_geometry = roi & new_mask
            result["geometryAudit"] = {"legacyRun1TerminalPixels": int(old_mask.sum()), "newTerminalPixels": int(new_mask.sum()),
                "oldOnlyTerminalPixels": int(np.count_nonzero(old_mask & ~new_mask)), "newOnlyTerminalPixels": int(np.count_nonzero(new_mask & ~old_mask)),
                "commonGeometryRoiPixels": int(common_geometry.sum()), "worldPositionErrorOnCommonGeometry": errors(old_position, new_position, common_geometry),
                "interpretation": "A changed hit mask is reported separately from material/color error on shared terminal surfaces."}
    if panels:
        output.parent.mkdir(parents=True, exist_ok=True)
    for name in CHANNELS:
        item = metadata[name]
        new = decode((captures / (name + ".bin")).read_bytes(), item)
        channel = frozen["channels"][name]
        row = {"newFullFrame": statistics(new), "sameDimensions": list(new.shape) == channel["shape"],
               "fullFrameSpatialComparable": name != "finalOutput" and list(new.shape) == channel["shape"],
               "baselineObservedRgbMeans": channel["observedRgbMeans"], "baselineObservedMaximumPairwiseError": channel["observedMaximumPairwiseError"],
               "baselineObservedTerminalRoiEnergy": channel["observedTerminalRoiEnergy"],
               "baselineObservedCoverageIntersectionEnergy": channel["observedCoverageIntersectionEnergy"]}
        means = np.array(row["newFullFrame"]["rgbMean"])
        low, high = np.array(channel["observedRgbMeans"]["min"]), np.array(channel["observedRgbMeans"]["max"])
        row["meanWithinThreeObservedRuns"] = np.logical_and(means >= low, means <= high).tolist()
        if row["sameDimensions"]:
            row["newTerminalRoi"] = statistics(new, roi)
            row["newNamedCoverageIntersectionRoi"] = statistics(new, intersection)
            row["coverageIntersectionXYWH"] = [0, 0, iw, ih]
            old_roi_mean_energy = np.mean([run["terminalRoi"]["rgbEnergy"] for run in channel["runs"]], axis=0)
            row["terminalRoiEnergyRatioToLegacyRunMean"] = [float(value / denominator) if denominator != 0 else None
                for value, denominator in zip(row["newTerminalRoi"]["rgbEnergy"], old_roi_mean_energy)]
            if name == "finalOutput":
                row["newExcludedCoverageBand"] = statistics(new, ~intersection)
                row["legacyExcludedCoverageBandEnergy"] = [
                    (np.array(run["fullFrame"]["rgbEnergy"]) - np.array(run["namedCoverageIntersectionRoi"]["rgbEnergy"])).tolist()
                    for run in channel["runs"]]
            comparisons = []
            for source in frozen["sources"]:
                old, _ = legacy_image(root, read_json(source["metadata"]), name)
                comparison = {"legacyCase": source["case"], "terminalRoi": errors(old, new, roi),
                              "namedCoverageIntersectionRoi": errors(old, new, intersection)}
                if common_geometry is not None:
                    comparison["commonGeometryRoi"] = errors(old, new, common_geometry)
                if row["fullFrameSpatialComparable"]:
                    comparison["fullFrame"] = errors(old, new)
                comparisons.append(comparison)
                if panels and source["case"] == CASES[0]:
                    preview_old, preview_new = (old[:ih, :iw], new[:ih, :iw]) if name == "finalOutput" else (old, new)
                    panel_path = output.with_name(output.stem + "-" + name + ".png")
                    make_panel(preview_old, preview_new, panel_path, "Named coverage intersection" if name == "finalOutput" else name)
                    row["panel"] = str(panel_path)
                    x, y, width, height = frozen["roi"]["boundingBoxXYWH"]
                    roi_panel_path = output.with_name(output.stem + "-" + name + "-terminal-roi.png")
                    make_panel(old[y:y+height, x:x+width], new[y:y+height, x:x+width], roi_panel_path,
                               f"Frozen terminal ROI x={x}, y={y}, w={width}, h={height}")
                    row["frozenTerminalRoiPanel"] = str(roi_panel_path)
            row["comparisons"] = comparisons
        else:
            row["spatialMetricsStatus"] = "not_comparable_dimensions_differ; no transpose, crop guess or resampling"
        result["channels"][name] = row
    result["diagnosticCompleted"] = True
    write_json(output, result)
    return result


def guide_statistics(values):
    values = values.astype(np.float64)
    return {"mean": values.mean(axis=0).tolist(), "min": values.min(axis=0).tolist(), "max": values.max(axis=0).tolist(),
            "p01": np.quantile(values, .01, axis=0).tolist(), "p50": np.quantile(values, .5, axis=0).tolist(),
            "p99": np.quantile(values, .99, axis=0).tolist(), "zeroFraction": (values == 0).mean(axis=0).tolist()}


def compare_guides(root, frozen_path, new_report, captures, output):
    frozen, roi = read_frozen(root, frozen_path)
    report = read_json(new_report)
    require(report.get("success") is True, "New capture run did not complete")
    metadata = {item["name"]: item for item in report["captures"]}
    position = decode((captures / "gPosW.bin").read_bytes(), metadata["gPosW"])
    require(position.shape[:2] == roi.shape, "Guide comparison requires identical dimensions")
    common = roi & (position[..., 3] > .5)
    require(common.any(), "No common terminal surfaces for guide comparison")
    result = {"purpose": "Independent raw NRD guide diagnostics on common terminal surfaces", "newReport": str(new_report),
              "newFrames": report["frames"], "roiPixels": int(common.sum()), "thresholdFrozenFromBaseline": "observed",
              "thresholdsTuned": False, "parityGate": "not_defined; semantic contract changes are reported explicitly",
              "guideSemantics": {"gLinDepth": "Legacy accumulated distance(ObjectRayDirection(),posW); new camera-space viewZ.",
                  "gNormalWRoughnessMaterialID": "oct normal xy, roughness z, reserved zero w.",
                  "gMVec": "Legacy and new store two-component screen displacement; legacy NRD configured world-space motion, new adapter screen-space motion."},
              "channels": {}}
    for name in ("gLinDepth", "gNormalWRoughnessMaterialID", "gMVec"):
        new_image = decode((captures / (name + ".bin")).read_bytes(), metadata[name])
        new_values = new_image[common].astype(np.float64)
        rows = []
        for source in frozen["sources"]:
            old_image, item = legacy_image(root, read_json(source["metadata"]), name)
            require(old_image.shape == new_image.shape, f"Guide shape mismatch: {name}")
            old_values = old_image[common].astype(np.float64)
            delta = new_values - old_values
            ratio_columns = []
            for channel in range(old_values.shape[1]):
                nonzero = old_values[:, channel] != 0
                ratio = new_values[nonzero, channel] / old_values[nonzero, channel]
                ratio_columns.append({"oldNonzeroPixels": int(nonzero.sum()),
                    "oldZeroNewNonzeroPixels": int(np.count_nonzero(~nonzero & (new_values[:, channel] != 0))),
                    "ratioMean": float(ratio.mean()) if ratio.size else None,
                    "ratioP01P50P99": np.quantile(ratio, [.01, .5, .99]).tolist() if ratio.size else None})
            row = {"case": source["case"], "oldStoredFile": item["storedFile"], "oldFormat": item["format"],
                "oldShape": list(old_image.shape), "oldStatistics": guide_statistics(old_values),
                "newStatistics": guide_statistics(new_values), "perComponentRmse": np.sqrt(np.mean(delta * delta, axis=0)).tolist(),
                "perComponentMae": np.abs(delta).mean(axis=0).tolist(), "perComponentMaxAbsolute": np.abs(delta).max(axis=0).tolist(),
                "perComponentExactEqualityFraction": (new_values == old_values).mean(axis=0).tolist(),
                "newOverOldNonzeroRatios": ratio_columns}
            if name == "gMVec":
                row["oldVectorMagnitude"] = guide_statistics(np.linalg.norm(old_values, axis=1)[:, None])
                row["newVectorMagnitude"] = guide_statistics(np.linalg.norm(new_values, axis=1)[:, None])
            rows.append(row)
        result["channels"][name] = {"newRawFile": str(captures / (name + ".bin")), "newFormat": metadata[name]["format"], "comparisons": rows}
    write_json(output, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "compare", "guides"))
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--old-root", type=Path, default=Path(r"D:\Thesis\HRender"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--frozen", type=Path)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--captures", type=Path)
    parser.add_argument("--panels", action="store_true")
    args = parser.parse_args()
    if args.action == "freeze":
        require(args.report is None and args.captures is None, "Freezing must not receive a new report")
        result = freeze(args.root.resolve(), args.old_root.resolve(), args.output)
    else:
        require(args.frozen is not None and args.report is not None, "Comparison requires --frozen and --report")
        if args.action == "guides":
            result = compare_guides(args.root.resolve(), args.frozen.resolve(), args.report.resolve(),
                                    (args.captures or args.report.parent).resolve(), args.output.resolve())
        else:
            result = compare(args.root.resolve(), args.frozen.resolve(), args.report.resolve(),
                             (args.captures or args.report.parent).resolve(), args.output.resolve(), args.panels)
    print(json.dumps({"action": args.action, "output": str(args.output), "thresholdFrozenFromBaseline": result["thresholdFrozenFromBaseline"],
                      "channels": list(result["channels"])}, indent=2))


if __name__ == "__main__":
    main()
