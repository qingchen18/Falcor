"""Run the frozen Release P4/P5 boundary matrix and retain every command and failure."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
from PIL import Image

from analyze_capture import analyze, read_captures


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prefix", default="p4-edge-final")
    parser.add_argument("--case", choices=["lifecycle", "no-lights", "clear-only", "bilateral"], action="append")
    args = parser.parse_args()
    require(args.prefix and all(c.isalnum() or c in "-_" for c in args.prefix), "Use a simple evidence prefix")
    root = Path(__file__).resolve().parents[2]
    runtime = root / "build/windows-vs2022/bin/Release"
    executable = runtime / "HRenderNew.exe"
    output = root / "build/migration-tests/Release"
    output.mkdir(parents=True, exist_ok=True)
    shader_paths = sorted((runtime / "shaders/HRender").rglob("*.slang"))
    identity = {"executable": str(executable), "exeSha256": sha256(executable),
                "shaderSha256": {str(path.relative_to(runtime)): sha256(path) for path in shader_paths}}
    water = root / "data/HRender/scenes/water-caustic/waterCaustic.pyscene"
    common = ["--headless", "--renderer", "sspm", "--width", "320", "--height", "200", "--photon-count", "65536",
              "--sampling-mode", "1", "--seed", "1337"]
    cases = {
        "lifecycle": ["--frames", "8", "--exercise-lifecycle", "--scene", str(water)],
        "no-lights": ["--frames", "2", "--no-nrd", "--scene", str(root / "data/HRender/NoLights.pyscene")],
        "clear-only": ["--frames", "4", "--clear-only"],
        "bilateral": ["--frames", "2", "--no-nrd", "--bilateral", "--display", "gFilteredImage", "--scene", str(water)],
    }
    summary_path = output / (args.prefix + "-summary.json")
    require(not summary_path.exists(), "Refusing to overwrite a previous boundary summary")
    summary = {**identity, "cases": {}, "passed": False,
               "scope": "Bounded Release functionality; internal contracts are distinct from legacy final-image parity."}
    selected = args.case or list(cases)
    for name, flags in cases.items():
        if name not in selected:
            continue
        folder = output / (args.prefix + "-" + name)
        folder.mkdir(exist_ok=False)
        report_path = folder / "result.json"
        command = [str(executable), *common, *flags, "--report", str(report_path), "--capture-dir", str(folder)]
        entry = {"command": command, "cwd": str(folder), **identity, "passed": False}
        write_json(folder / "command.json", entry)
        require(sha256(executable) == identity["exeSha256"], "Executable changed before the case")
        require(all(sha256(path) == identity["shaderSha256"][str(path.relative_to(runtime))] for path in shader_paths), "Shader changed before the case")
        started = time.monotonic()
        print("P4_EDGE_START", name, flush=True)
        try:
            env = os.environ.copy()
            env["PYTHONIOENCODING"] = "utf-8"
            with (folder / "console.log").open("wb") as log:
                process = subprocess.run(command, cwd=folder, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=240)
            entry["processExitCode"] = process.returncode
            require(process.returncode == 0, f"Application exit code {process.returncode}")
            entry["linearCaptureAudit"] = analyze(report_path, preview=True)
            report, images = read_captures(report_path)
            require(report.get("success") is True, "Application did not complete its requested frame count")
            entry["sspm"] = report["sspm"]
            entry["nrdProperties"] = report.get("nrdProperties")
            entry["nrdHistoryResets"] = report.get("nrdHistoryResets")
            if name != "clear-only":
                validation_command = [sys.executable, str(root / "scripts/validate_sspm.py"), str(report_path), "--captures", str(folder),
                                      "--output", str(folder / "sspm-contract-audit.json")]
                if name in ("lifecycle", "bilateral"):
                    validation_command.append("--expect-lit")
                if name == "lifecycle":
                    validation_command.append("--expect-lifecycle")
                with (folder / "sspm-validator.log").open("wb") as log:
                    validation = subprocess.run(validation_command, cwd=root, stdout=log, stderr=subprocess.STDOUT, timeout=120)
                entry["contractValidationCommand"] = validation_command
                entry["contractValidationExitCode"] = validation.returncode
                require(validation.returncode == 0, "SSPM independent contract audit failed")
            if name == "lifecycle":
                require(report.get("nrdToggleExercised") is True, "NRD toggle was not exercised")
                require(report.get("nrdHistoryResets") == 4, "Expected NRD graph resets on first frame, resize, reload and re-enable; disabling bypasses the graph")
                require(report["sspm"]["generatedFrames"] == 6, "Expected photon generation only for first frame, resize, camera, reload and both toggles")
                require(report["sspm"]["frameSinceReset"] == 3, "Static frames after the last toggle did not reuse photon history")
                entry["lifecycleCompleted"] = report.get("lifecycleCompleted")
                entry["nrdToggleExercised"] = report.get("nrdToggleExercised")
                entry["cameraMoveExercised"] = report.get("cameraMoveExercised")
            if name in ("no-lights", "bilateral"):
                require(report["sspm"]["generatedFrames"] == 1, "Static scene regenerated photons after its first frame")
            if name == "clear-only":
                require(report["sspm"]["generatedFrames"] == 0, "Clear-only renderer generated photons")
            if name in ("no-lights", "clear-only"):
                require(report["sspm"]["launchedPhotons"] == 0 and report["sspm"]["screenDeposits"] == 0, "Unlit/clear-only run emitted photons")
                require(report["sspm"]["allocatedPhotons"] == 0, "Unlit/clear-only run allocated light samples")
                for channel in ("gPhotonRadiance", "gSpecularRadianceHitDist", "finalOutput"):
                    require(np.count_nonzero(images[channel][..., :3]) == 0, f"Unlit RGB output is not zero: {channel}")
                entry["zeroLightAndOutputProof"] = True
            if name == "bilateral":
                preview = np.asarray(Image.open(folder / "desktop-preview.png").convert("RGB"))
                require(preview.size > 0 and np.count_nonzero(preview) > 0, "Bilateral display PNG is empty/black")
                entry["bilateralPreviewNonzeroValues"] = int(np.count_nonzero(preview))
                entry["bilateralProofLimit"] = "Auxiliary branch execution/display only; final-shading parity uses the original raw flux branch."
            require(sha256(executable) == identity["exeSha256"], "Executable changed while the case ran")
            require(all(sha256(path) == identity["shaderSha256"][str(path.relative_to(runtime))] for path in shader_paths), "Shader changed while the case ran")
            entry["passed"] = True
        except Exception as error:
            entry["error"] = f"{type(error).__name__}: {error}"
        entry["elapsedSeconds"] = time.monotonic() - started
        write_json(folder / "boundary-audit.json", entry)
        summary["cases"][name] = entry
        write_json(summary_path, summary)
        print("P4_EDGE_RESULT", name, entry["passed"], entry.get("error", ""), flush=True)
    summary["passed"] = all(entry["passed"] for entry in summary["cases"].values()) and bool(summary["cases"])
    write_json(summary_path, summary)
    print(json.dumps({"summary": str(summary_path), "passed": summary["passed"], "cases": {name: entry["passed"] for name, entry in summary["cases"].items()}}, indent=2), flush=True)
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
