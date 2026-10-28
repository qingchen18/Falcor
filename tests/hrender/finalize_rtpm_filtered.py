"""Consolidate accepted filtered RTPM and actual emissive-only branch evidence."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    root = Path(__file__).resolve().parents[2]
    output = root / "build/migration-tests/Release"
    full_folder = output / "p6-rtpm-full-on-accepted"
    full = read(full_folder / "p6-validator.json")
    filtered = read(full_folder / "filtered-validator.json")
    emissive = read(output / "p46-emissive-only-summary.json")
    assert full["passed"] and filtered["nrd"]["passed"] and emissive["passed"]
    assert full["processExitCode"] == 0 and full["denoise"]
    assert full["executableSha256"] == emissive["executableSha256"]
    for case in emissive["cases"].values():
        assert case["passed"] and case["processExitCode"] == 0 and case["finalFormula"]["passed"]
    before = np.fromfile(output / "p6-rtpm-full-off/gSpecularRadianceHitDist.bin", dtype="<f4")
    after = np.fromfile(full_folder / "gSpecularRadianceHitDist.bin", dtype="<f4")
    assert np.array_equal(before, after), "NRD changed the producer's authoritative raw gather"
    paths = [root / "Source/HRender/Passes" / name for name in
             ["RTPM.cpp", "RTPM.h", "PhotonAccelerationStructure.cpp", "PhotonAccelerationStructure.h", "DenoiseAndShade.cpp", "DenoiseAndShade.h"]]
    paths.extend(sorted((root / "Source/HRender/Shaders/RTPM").glob("*.slang")))
    paths.extend(root / "Source/HRender/Shaders" / name for name in
                 ["LegacySampling.slang", "FinalShading.cs.slang", "PrepareNRD.cs.slang", "VBufferPM/VBufferPM.rt.slang"])
    paths.extend(root / "Source/HRender/Pipeline" / name for name in ["ResourceManager.cpp", "RenderingPipeline.cpp"])
    result = {"recordedUtc": datetime.now(timezone.utc).isoformat(), "passed": True,
              "executableSha256": full["executableSha256"], "filteredDefault": full,
              "nrdActualReadback": filtered["nrd"], "emissiveOnly": emissive,
              "rawGatherOnOff": {"exactlyEqualFloat32Components": int(before.size), "maxAbsoluteError": 0.0,
                                 "earlierOffReport": "build/migration-tests/Release/p6-rtpm-full-off/result.json"},
              "acceptedSourceSha256": {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
              "legacyPreservation": read(root / "docs/migration/baseline/preservation-check.json"),
              "proofLimits": ["Static filtered validation complements the main P5 temporal motion tests; it does not replace them.",
                              "Earlier P6 off/edge evidence is preserved in p6-validation.json with its original executable provenance.",
                              "SSPM and RTPM retain different research normalization formulas; their emissive output energy is not expected to match.",
                              "No claim of bitwise equivalence to Falcor5.2; source changes and shader dependency versions are recorded separately."]}
    target = root / "docs/migration/p6-filtered-validation.json"
    target.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"passed": True, "evidence": str(target), "executableSha256": result["executableSha256"]}, indent=2))


if __name__ == "__main__":
    main()
