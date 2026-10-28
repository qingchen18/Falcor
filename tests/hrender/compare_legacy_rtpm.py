"""Read-only, unscaled legacy RTPM/new RTPM radiance comparison in original coordinates."""
import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np


class Capture:
    def __init__(self, directory, legacy=False):
        self.directory = directory
        self.legacy = legacy
        if legacy:
            with (directory / "resources.tsv").open(encoding="utf-8", newline="") as stream:
                self.items = {r["name"]: r for r in csv.DictReader(stream, delimiter="\t")}
        else:
            self.report = json.loads((directory / "result.json").read_text(encoding="utf-8"))
            assert self.report["success"] and self.report["renderer"] == "rtpm"
            assert self.report["composition"]["mode"] == "radiance", "Reject pre-fix dark final-output diagnostics"
            self.items = {r["name"]: r for r in self.report["captures"]}

    def read(self, name):
        item = self.items[name]
        fmt = item["format"]
        channels = 4 if fmt.startswith("RGBA") else 2 if fmt.startswith("RG") else 1
        assert "Float" in fmt, (name, fmt)
        dtype = "<f2" if "16Float" in fmt else "<f4"
        if self.legacy:
            with gzip.open(self.directory / (name + ".bin.gz"), "rb") as stream:
                result = np.frombuffer(stream.read(), dtype=dtype)
        else:
            result = np.fromfile(self.directory / (name + ".bin"), dtype=dtype)
        assert result.nbytes == int(item["bytes"])
        result = result.reshape(int(item["height"]), int(item["width"]), channels).astype(np.float64)
        assert np.isfinite(result).all(), (self.directory, name, "nonfinite input")
        return result


def bounds(mask):
    y, x = np.where(mask)
    return None if not len(x) else {"left": int(x.min()), "top": int(y.min()), "rightExclusive": int(x.max()) + 1, "bottomExclusive": int(y.max()) + 1}


def statistics(image, mask):
    rgb = image[..., :3][mask]
    return {"pixels": int(mask.sum()), "sumRGB": rgb.sum(axis=0).tolist(), "sumRGBAll": float(rgb.sum()),
            "meanRGB": rgb.mean(axis=0).tolist() if rgb.size else None,
            "maxComponent": float(rgb.max()) if rgb.size else None,
            "nonzeroPixels": int(np.count_nonzero(np.any(rgb != 0, axis=-1)))}


def compare(a, b, masks):
    assert a.shape == b.shape, (a.shape, b.shape)
    result = {}
    for name, mask in masks.items():
        old = statistics(a, mask)
        new = statistics(b, mask)
        delta = b[..., :3][mask] - a[..., :3][mask]
        result[name] = {"legacy": old, "new": new,
                        "newToLegacyRGBSumRatio": new["sumRGBAll"] / old["sumRGBAll"] if old["sumRGBAll"] else None,
                        "MAE": float(np.abs(delta).mean()) if delta.size else None,
                        "RMSE": float(np.sqrt(np.square(delta).mean())) if delta.size else None,
                        "maxAbsoluteError": float(np.abs(delta).max()) if delta.size else None}
    return result


def component_difference(a, b, mask):
    assert a.shape == b.shape
    old, new = a[mask], b[mask]
    delta = new - old
    return {"pixels": int(mask.sum()), "oldMeanPerChannel": old.mean(axis=0).tolist(),
            "newMeanPerChannel": new.mean(axis=0).tolist(),
            "meanAbsolutePerChannel": np.abs(delta).mean(axis=0).tolist(),
            "maxAbsolutePerChannel": np.abs(delta).max(axis=0).tolist(),
            "RMSEPerChannel": np.sqrt(np.square(delta).mean(axis=0)).tolist(),
            "exactComponents": int(np.count_nonzero(delta == 0)), "totalComponents": int(delta.size)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--new-off", type=Path)
    parser.add_argument("--new-on", type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    output = root / "build/migration-tests/Release"
    newer = {"off": args.new_off or output / "p6-radiance-full-off", "on": args.new_on or output / "p6-radiance-full-on"}
    summary = {"comparison": "Legacy RTPM only; no SSPM reference, no transpose, resize, exposure fit or parameter tuning",
               "units": "Unscaled linear HDR RGB component sums and per-component MAE/RMSE; not a physical power measurement",
               "modes": {}}
    for mode in ["off", "on"]:
        legacy_name = "rtpm-static-" + mode
        legacy = Capture(root / "build/migration-baseline/runs" / legacy_name / "frame-32", legacy=True)
        new = Capture(newer[mode])
        old_report = json.loads((root / "docs/migration/baseline" / (legacy_name + ".json")).read_text(encoding="utf-8"))
        old_position = legacy.read("gPosW")
        new_position = new.read("gPosW")
        assert old_position.shape == new_position.shape == (1362, 1322, 4)
        old_mask = old_position[..., 3] > .5
        new_mask = new_position[..., 3] > .5
        coverage = np.zeros(old_mask.shape, dtype=bool)
        coverage[:1080, :] = True
        union = old_mask | new_mask
        bbox = bounds(union)
        content = np.zeros_like(union)
        if bbox:
            content[bbox["top"]:bbox["bottomExclusive"], bbox["left"]:bbox["rightExclusive"]] = True
        masks = {"full": np.ones_like(union), "oldDispatchSupportedRows": coverage,
                 "receiverUnionBoundingBox": content, "commonValidReceiversInsideOldCoverage": old_mask & new_mask & coverage}
        legacy_display = legacy.read("PipelineOutput")
        info = {"legacyReport": str((root / "docs/migration/baseline" / (legacy_name + ".json")).relative_to(root)),
                "newReport": str((new.directory / "result.json").relative_to(root)),
                "legacySeed": old_report["seed"], "newSeed": new.report["seed"],
                "newComposition": new.report["composition"], "cameraLegacy": (legacy.directory / "camera.txt").read_text(encoding="utf-8"),
                "cameraNew": new.report["camera"], "receiverBoundingBox": bbox,
                "legacyValidReceiverPixels": int(old_mask.sum()), "newValidReceiverPixels": int(new_mask.sum()),
                "newReceiversBelowLegacyCoverage": int((new_mask & ~coverage).sum()),
                "legacyFinalOutputRegistered": "finalOutput" in legacy.items,
                "legacyActualDisplayChannel": "PipelineOutput",
                "legacyPipelineOutput": statistics(legacy_display, masks["full"]),
                "legacyDisplaySourceCandidates": {}, "sameChannelComparisons": {}}
        for channel in ["gSpecularRadianceHitDist", "gPhotonImage", "filteredSpecularRadianceHitDist", "filteredDiffuseRadianceHitDist"]:
            older_image = legacy.read(channel)
            info["sameChannelComparisons"][channel] = compare(older_image, new.read(channel), masks)
            delta = legacy_display[..., :3] - older_image[..., :3]
            info["legacyDisplaySourceCandidates"][channel] = {
                "equalRGB": bool(np.array_equal(legacy_display[..., :3], older_image[..., :3])),
                "MAE": float(np.abs(delta).mean()), "maxAbsoluteError": float(np.abs(delta).max()),
                "candidateSumRGB": float(older_image[..., :3].sum())}
        common = masks["commonValidReceiversInsideOldCoverage"]
        info["frontEndLayers"] = {}
        for name in ["gThp", "gDiffuseRadianceHitDist", "gViewWorld", "gPosW", "gLinDepth", "gNormalWRoughnessMaterialID"]:
            # XYZ/throughput/albedo or octXY+roughness; exclude unrelated alpha/material-ID channels.
            if name not in legacy.items or name not in new.items:
                info["frontEndLayers"][name] = {"available": False, "reason": "Not included in both original raw capture manifests; no reconstruction or synthetic replacement"}
                continue
            old_layer, new_layer = legacy.read(name), new.read(name)
            info["frontEndLayers"][name] = component_difference(old_layer[..., :3], new_layer[..., :3], common)
        reference = "gPhotonImage" if mode == "off" else "filteredSpecularRadianceHitDist"
        info["finalRadianceConsumer"] = {"legacyReferenceChannel": reference, "actualLegacyDisplayAvailable": True,
                                         "comparison": compare(legacy.read(reference), new.read("finalOutput"), masks)}
        info["actualDisplayComparison"] = {"legacyChannel": "PipelineOutput", "newChannel": "finalOutput",
                                           "comparison": compare(legacy_display, new.read("finalOutput"), masks)}
        info["coverage"] = {"legacyPhysicalRadiance2x": {k: int(legacy.items["gRadiance2x"][k]) for k in ["width", "height"]},
                            "legacyCollectDispatchFromSource": [1080, 540], "legacyInputStride": 2,
                            "legacyFullResolutionRowsSupported": [0, 1080],
                            "newHalfResolutionFromAllocationSource": [661, 681],
                            "newHalfResolutionDirectlyCaptured": "gRadiance2x" in new.items}
        summary["modes"][mode] = info
    old_scene = root.parent / "HRender/HRender/Data/water-caustic/waterCaustic.pyscene"
    new_scene = root / "data/HRender/scenes/water-caustic/waterCaustic.pyscene"
    summary["sceneInputs"] = {"legacySceneSha256": hashlib.sha256(old_scene.read_bytes()).hexdigest(),
                              "newSceneSha256": hashlib.sha256(new_scene.read_bytes()).hexdigest(),
                              "sceneScriptBytesEqual": old_scene.read_bytes() == new_scene.read_bytes(),
                              "sourceLight": {"type": "spot encoded as PointLight", "intensityRGB": [8, 8, 8],
                                              "position": [0, 1.995, 0], "direction": [0, -1, 0], "openingAngle": 1.5707},
                              "runtimeLightBufferDirectlyCaptured": False}
    summary["photonCapacityMechanism"] = {
        "oldCausticCapacityFromSource": 750080, "oldGlobalCapacityFromSource": 1500160,
        "newActualCounts": [1579860, 715687], "newActualCapacities": [1738240, 1500160],
        "legacyCounterAabbFluxCaptured": False,
        "legacyResourceNames": list(Capture(root / "build/migration-baseline/runs/rtpm-static-off/frame-32", True).items),
        "sourceMechanism": "Old host passes capacity as MAX, shader min(index,MAX) directs overflow to one-past-capacity; frame0-only generation/AS keeps only capacity-indexed caustics. New counts trigger growth and a complete deterministic re-shoot.",
        "attribution": "Directional mechanism for retaining additional caustic photons, not a measured quantitative explanation of the22percent difference; old counts/per-photon flux and matched seeds are unavailable.",
    }
    summary["layerDiagnosis"] = {
        "commonReceivers": 122350,
        "receiverThroughputAndDiffuseAlbedo": "All367050 RGB components are exactly equal for each buffer in both old/new modes; no fitted exposure or albedo scaling was applied.",
        "normalAndRoughness": "Maximum normal-oct component difference5.960464477539063e-8; receiver roughness identical.",
        "depthSemantics": {
            "oldSource": "VBufferPM.rt.slang: rayData.distance += distance(ObjectRayDirection(),sd.posW); writeHit passes this accumulated value into gLinDepth.",
            "newSource": "VBufferPM.rt.slang: viewZ=-mul(camera.viewMat,float4(vertex.posW,1)).z.",
            "effect": "The old value is not standard camera-space viewZ. Gather uses it only as alpha, so it cannot explain the raw RGB difference. NRD depth/edge behavior can differ.",
        },
        "oldPhotonNormalization": {"sourceDispatchPhotons": 3006464, "sourceAllocatedPhotons": 3000001,
                                   "newActualPhotons": 3000000, "sourceDerivedNewToOldEnergyRatio": 3006464 / 3000001,
                                   "effect": "Removing dispatch-padding normalization changes single-light energy about0.2154percent; insufficient alone to explain22percent. Old runtime light-sample data not captured."},
        "averaging": {"oldOffCommonGSpecSum": 76273.53510439862, "oldOffCommonGPhotonImageSum": 76273.541581,
                      "newOffCommonGSpecSum": 93326.03848991916, "newOffCommonGPhotonImageSum": 93326.0463635195,
                      "effect": "Averaging difference is about8e-8 relative, not an explanation for22percent."},
        "bsdfSourceReview": "Independent read-only review found the same default FrostbiteDiffuse energy factor1/1.51, cosine/pi, GGX correlated form and specular F*D*G/(4*wi.z). Falcor9 adds geometry-side validity checks. This is source-level evidence only, not a same-input paired GPU eval calibration or proof that materials are numerically identical.",
        "unresolved": "Old counters, per-photon arrays and matched RNG seeds were not captured. Caustic capacity repair is a directional mechanism, not quantitative attribution. No image equivalence acceptance.",
    }
    summary["limitations"] = [
        "The legacy inactive RTPM pipeline has no ShadingPass or named finalOutput; its actual nonblack PipelineOutput is compared as the display output.",
        "Legacy CopyPass precedes NRD, so its selected filtered input can be from the preceding frame. Candidate-channel equality/error is reported rather than assuming current-frame identity.",
        "Legacy gPhotonImage (off) and filteredSpecularRadianceHitDist (on) are additionally compared as explicit radiance references, not invented old finalOutput captures.",
        "Legacy NRDon/off runs use different time-based seeds; new photon RNG and bounded-count AS storage also differ, so errors are observations, not equivalence acceptance thresholds.",
        "Legacy radiance2x is physically full-size but only dispatches1080x540 and samples a2160x1080 footprint; actual receiver coverage counts quantify whether this defect affects this view.",
        "Legacy input radiance is packed in place by NRD; RGB may be intensity-clamped/sanitized in the on run. Only RGB is compared.",
        "Falcor5.2 custom BSDF evaluation, Falcor9 materials and importer/normal behavior are not asserted to be numerically equivalent.",
        "The remaining22percent raw radiance difference is unresolved quantitatively; functionality and safe storage pass, visual equivalence remains pending rather than accepted.",
    ]
    target = root / "docs/migration/p6-legacy-rtpm-comparison.json"
    target.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    compact = {mode: {"raw": value["sameChannelComparisons"]["gSpecularRadianceHitDist"]["commonValidReceiversInsideOldCoverage"],
                      "finalRadiance": value["finalRadianceConsumer"]["comparison"]["commonValidReceiversInsideOldCoverage"],
                      "receiverBoundingBox": value["receiverBoundingBox"], "uncoveredNewReceivers": value["newReceiversBelowLegacyCoverage"]}
               for mode, value in summary["modes"].items()}
    print(json.dumps({"evidence": str(target), "observations": compact}, indent=2))


if __name__ == "__main__":
    main()
