"""Record final RTPM functional proofs while keeping visual differences explicitly open."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess

import numpy as np


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    root = Path(__file__).resolve().parents[2]
    release = root / "build/migration-tests/Release"
    debug = root / "build/migration-tests/Debug"
    full = {mode: read(release / ("p6-radiance-full-" + mode) / "p6-validator.json") for mode in ["off", "on"]}
    small = read(release / "p6-radiance-small-summary.json")
    debug_case = read(debug / "p6-radiance-debug-summary.json")
    filtered = read(release / "p6-radiance-full-on/filtered-validator.json")
    assert small["passed"] and debug_case["passed"] and filtered["nrd"]["passed"]
    evidence = []
    for folder in [release / "p6-radiance-small-off", release / "p6-radiance-small-on",
                   release / "p6-radiance-full-off", release / "p6-radiance-full-on", debug / "p6-radiance-debug-on"]:
        report = read(folder / "result.json")
        invocation = read(folder / "invocation.json")
        audit = read(folder / "numeric-audit.json")
        expected = "filteredSpecularRadianceHitDist" if report["denoise"] else "gPhotonImage"
        assert report["success"] and report["composition"] == {"mode": "radiance", "fluxSource": expected}
        assert invocation["processExitCode"] == 0 and audit["finalFormula"]["passed"]
        assert audit["finalFormula"]["maxAbsoluteError"] == 0
        assert report["rtpm"]["generationCount"] == report["rtpm"]["asBuildCount"] == 1
        evidence.append({"directory": str(folder.relative_to(root)), "composition": report["composition"],
                         "invocation": invocation, "finalRGBFormula": audit["finalFormula"],
                         "artifacts": {p.name: {"bytes": p.stat().st_size, "sha256": sha(p)} for p in sorted(folder.iterdir())
                                       if p.suffix in {".json", ".bin", ".png", ".log"}}})
    before = np.fromfile(release / "p6-radiance-full-off/gSpecularRadianceHitDist.bin", dtype="<f4")
    after = np.fromfile(release / "p6-radiance-full-on/gSpecularRadianceHitDist.bin", dtype="<f4")
    assert np.array_equal(before, after)
    preservation = read(root / "docs/migration/baseline/preservation-check.json")
    assert preservation["passed"]
    env = dict(os.environ, GIT_OPTIONAL_LOCKS="0")
    reference = Path(r"D:\Project\Falcor")
    reference_status = subprocess.check_output(["git", "-C", str(reference), "status", "--porcelain=v1"], env=env).decode("utf-8")
    assert reference_status == "", reference_status
    source_paths = sorted((root / "Source/HRender/Passes").glob("RTPM.*"))
    source_paths += sorted((root / "Source/HRender/Passes").glob("PhotonAccelerationStructure.*"))
    source_paths += sorted((root / "Source/HRender/Shaders/RTPM").glob("*.slang"))
    source_paths += [root / "Source/HRender/Shaders" / name for name in
                     ["PhotonAsProbe.rt.slang", "LegacySampling.slang", "FinalShading.cs.slang", "PrepareNRD.cs.slang", "VBufferPM/VBufferPM.rt.slang"]]
    source_paths += [root / "Source/HRender/Passes" / name for name in ["DenoiseAndShade.cpp", "DenoiseAndShade.h"]]
    source_paths += [root / "Source/HRender/Pipeline" / name for name in ["ResourceManager.cpp", "RenderingPipeline.cpp"]]
    comparison = read(root / "docs/migration/p6-legacy-rtpm-comparison.json")
    result = {"recordedUtc": datetime.now(timezone.utc).isoformat(), "passed": True,
              "passedScope": "RTPM functional, safe storage, raw gather, real NRD execution, direct-radiance final consumer; image equivalence remains open",
              "functionalPassed": True, "visualEquivalenceAccepted": False,
              "visualStatus": "Unresolved approximately22percent raw radiance difference against actual legacy RTPM; requires further quality acceptance",
              "fullDefault": full, "smallRelease": small, "debugTargeted": debug_case,
              "nrdActualReadback": filtered["nrd"], "evidence": evidence,
              "rawGatherOnOff": {"exactlyEqualFloat32Components": int(before.size), "maxAbsoluteError": 0.0},
              "sourceSha256": {str(p.relative_to(root)): sha(p) for p in source_paths},
              "legacyComparison": {"path": "docs/migration/p6-legacy-rtpm-comparison.json",
                                   "sha256": sha(root / "docs/migration/p6-legacy-rtpm-comparison.json"),
                                   "ROI": comparison["modes"]["off"]["receiverBoundingBox"],
                                   "commonReceiverOffRaw": comparison["modes"]["off"]["sameChannelComparisons"]["gSpecularRadianceHitDist"]["commonValidReceiversInsideOldCoverage"],
                                   "diagnosis": comparison["layerDiagnosis"]},
              "legacyPreservation": preservation,
              "referenceFalcor": {"path": str(reference), "readOnlyGitInspection": True, "clean": True,
                                  "head": subprocess.check_output(["git", "-C", str(reference), "rev-parse", "HEAD"], env=env).decode().strip()},
              "reusedIndependentProofs": {
                  "releaseAs": "build/migration-tests/Release/p6-as-probe/p6-validator.json",
                  "debugAs": "build/migration-tests/Debug/p6-as-probe-accepted/targeted-validator.json",
                  "edgeStorageAndMaskOnly": "build/migration-tests/Release/p6-edge-final-summary.json",
                  "emissiveTransportOnly": "build/migration-tests/Release/p46-emissive-only-summary.json",
                  "scope": "Earlier executable provenance remains in each file. AS, storage, count, raw decomposition and emissive-branch transport are reusable; earlier RTPM final display used incorrect composition and is rejected."},
              "rejectedDisplayReports": ["docs/migration/p6-validation.json", "docs/migration/p6-filtered-validation.json"],
              "buildProvenance": "Accepted transport/display GPU proofs retain their recorded d945 Release/f64 Debug hashes. A later UI-only sampling-widget/report-state build is validated separately by the parent task, not substituted for these runs.",
              "limits": ["No transpose, resize, exposure fit or legacy parameter tuning.",
                         "Legacy counters and per-photon arrays were not captured; capacity repair is not a quantified explanation for the22percent difference.",
                         "Legacy and new seeds/RNG, material implementation, NRD version and depth semantics differ.",
                         "Capture-inclusive elapsed time is not an FPS benchmark."]}
    target = root / "docs/migration/p6-radiance-validation.json"
    target.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"functionalPassed": True, "visualEquivalenceAccepted": False,
                      "evidence": str(target), "preservation": preservation, "referenceClean": True}, indent=2))


if __name__ == "__main__":
    main()
