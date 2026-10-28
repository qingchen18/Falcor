"""Run bounded P6 edge cases on the existing Release build; no source/build edits."""
import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

from validate_rtpm import decompose, validate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--configuration", choices=["Debug", "Release"], default="Release")
    parser.add_argument("--case", choices=["both", "caustic", "global", "overflow", "empty"], action="append")
    parser.add_argument("--prefix", default="p6-edge", help="Fresh evidence directory and summary prefix")
    args = parser.parse_args()
    assert args.prefix and all(c.isalnum() or c in "-_" for c in args.prefix), "Use a simple directory prefix"
    root = Path(__file__).resolve().parents[2]
    runtime = root / "build/windows-vs2022/bin" / args.configuration
    executable = runtime / "HRenderNew.exe"
    output = root / "build/migration-tests" / args.configuration
    common = ["--headless", "--renderer", "rtpm", "--no-nrd", "--frames", "12", "--width", "320", "--height", "200", "--seed", "1337"]
    cases = {
        "both": ("normal", ["--photon-count", "65536"]),
        "caustic": ("normal", ["--photon-count", "65536", "--caustic-only"]),
        "global": ("normal", ["--photon-count", "65536", "--global-only"]),
        "overflow": ("overflow", ["--photon-count", "100000", "--caustic-capacity", "512", "--global-capacity", "512"]),
        "empty": ("empty", ["--photon-count", "65536", "--scene", str(root / "tests/hrender/fixtures/PhotonNoLights.pyscene")]),
    }
    summary = {"executable": str(executable), "executableSha256": hashlib.sha256(executable.read_bytes()).hexdigest(), "cases": {}}
    selected = args.case or list(cases)
    paths = {}
    for name, (expect, flags) in cases.items():
        if name not in selected: continue
        folder = output / (args.prefix + "-" + name)
        folder.mkdir(parents=True, exist_ok=True)
        report = folder / "result.json"
        report.unlink(missing_ok=True)
        command = [str(executable), *common, *flags, "--report", str(report), "--capture-dir", str(folder)]
        started = time.monotonic()
        print("P6_EDGE_START", name, flush=True)
        with (folder / "console.log").open("w", encoding="utf-8") as log:
            process = subprocess.run(command, cwd=folder, stdout=log, stderr=subprocess.STDOUT, timeout=240)
        assert process.returncode == 0, (name, process.returncode, folder / "console.log")
        result = validate(report, expect)
        result.update({"command": command, "processExitCode": process.returncode, "elapsedSeconds": time.monotonic() - started})
        (folder / "p6-validator.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        summary["cases"][name] = result
        (output / (args.prefix + "-summary.json")).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        paths[name] = report
        print("P6_EDGE_PASS", name, result["statistics"], flush=True)
        # Stop requests from the build coordinator take effect between complete cases.
        if (output / "p6-edge-stop-requested").exists():
            summary["stoppedBetweenCases"] = True
            (output / (args.prefix + "-summary.json")).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
            return
    if all(name in paths for name in ["both", "caustic", "global"]):
        summary["maskDecomposition"] = decompose([paths[name] for name in ["both", "caustic", "global"]])
    summary["passed"] = True
    summary["proofLimits"] = ["The gather and AS checks do not prove final-shading or NRD acceptance; analyze_capture.py verifies those separately."]
    (output / (args.prefix + "-summary.json")).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
