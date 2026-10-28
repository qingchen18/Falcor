"""Consolidate completed P6 evidence; requires actual full-size and edge passes."""
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from analyze_capture import analyze


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    root = Path(__file__).resolve().parents[2]
    output = root / "build/migration-tests/Release"
    edges = read(output / "p6-edge-final-summary.json")
    full = read(output / "p6-rtpm-full-off/p6-validator.json")
    probe = read(output / "p6-as-probe/p6-validator.json")
    assert edges["passed"] and full["passed"] and probe["passed"]
    assert len(edges["cases"]) == 5
    audits = {}
    for name, case in edges["cases"].items():
        assert case["passed"] and case["processExitCode"] == 0
        report = Path(case["report"])
        path = report.parent / "numeric-audit.json"
        audit = read(path) if path.is_file() else analyze(report, preview=True)
        assert audit["finalFormula"]["passed"]
        audits[name] = {"report": str(report.relative_to(root)), "expect": case["expect"],
                        "statistics": case["statistics"], "rawRadianceSum": case["rawRadianceSum"],
                        "finalRadianceSum": case["finalRadianceSum"], "finalFormula": audit["finalFormula"],
                        "processExitCode": 0}
    files = [root / "Source/HRender/Passes" / name for name in
             ["RTPM.cpp", "RTPM.h", "PhotonAccelerationStructure.cpp", "PhotonAccelerationStructure.h"]]
    files.extend(sorted((root / "Source/HRender/Shaders/RTPM").glob("*.slang")))
    files.append(root / "Source/HRender/Shaders/PhotonAsProbe.rt.slang")
    files.append(root / "Source/HRender/Shaders/LegacySampling.slang")
    result = {
        "recordedUtc": datetime.now(timezone.utc).isoformat(), "passed": True,
        "configuration": "Release; D3D12; RTX4070Laptop; legacy sampling mode1; seed1337; NRD off",
        "asProbe": {**probe["asProbe"], "report": "build/migration-tests/Release/p6-as-probe/result.json"},
        "edgesExecutableSha256": edges["executableSha256"], "edgeCases": audits,
        "maskDecomposition": edges["maskDecomposition"],
        "fullDefault": full,
        "sourceSha256": {str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest() for path in files},
        "legacyPreservation": read(root / "docs/migration/baseline/preservation-check.json"),
        "proofLimits": ["The former black-final-output runs remain in their original directories; the edge-final cases verify the corrected executable.",
                        "This report validates photon transport, AS and final-shading algebra without NRD; NRD and temporal acceptance are tracked by the main migration.",
                        "Legacy code defects and Falcor9 material differences prevent a claim of bitwise image equivalence.",
                        "Elapsed capture time includes GPU readback, shader compilation and shared-machine contention; it is not an FPS benchmark."],
    }
    target = root / "docs/migration/p6-validation.json"
    target.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"passed": True, "evidence": str(target), "fullCounts": full["statistics"]["counts"]}, indent=2))


if __name__ == "__main__":
    main()
