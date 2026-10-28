"""Reject double-albedo composition in fresh, bounded RTPM on/off proofs."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

from analyze_capture import analyze
from validate_rtpm import validate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--configuration", choices=["Debug", "Release"], default="Release")
    parser.add_argument("--prefix", default="p6-radiance-small")
    parser.add_argument("--on-only", action="store_true")
    args = parser.parse_args()
    assert args.prefix and all(c.isalnum() or c in "-_" for c in args.prefix)
    root = Path(__file__).resolve().parents[2]
    exe = root / "build/windows-vs2022/bin" / args.configuration / "HRenderNew.exe"
    output = root / "build/migration-tests" / args.configuration
    summary = {"executableSha256": hashlib.sha256(exe.read_bytes()).hexdigest(), "cases": {}}
    for mode in (["on"] if args.on_only else ["off", "on"]):
        folder = output / (args.prefix + "-" + mode)
        folder.mkdir(parents=True, exist_ok=True)
        assert not (folder / "console.log").exists(), "Select a fresh prefix to preserve prior diagnostics"
        report = folder / "result.json"
        command = [str(exe), "--headless", "--renderer", "rtpm", "--photon-count", "65536", "--width", "320", "--height", "200",
                   "--frames", "12", "--seed", "1337", "--report", str(report), "--capture-dir", str(folder)]
        if mode == "off": command.append("--no-nrd")
        invocation = {"command": command, "executableSha256": summary["executableSha256"]}
        (folder / "invocation.json").write_text(json.dumps(invocation, indent=2) + "\n", encoding="utf-8")
        print("RADIANCE_SMALL_START", args.configuration, mode, flush=True)
        start = time.monotonic()
        with (folder / "console.log").open("w", encoding="utf-8") as log:
            process = subprocess.run(command, cwd=folder, stdout=log, stderr=subprocess.STDOUT, timeout=300)
        invocation.update({"processExitCode": process.returncode, "elapsedSeconds": time.monotonic() - start})
        (folder / "invocation.json").write_text(json.dumps(invocation, indent=2) + "\n", encoding="utf-8")
        assert process.returncode == 0, (process.returncode, folder / "console.log")
        result = validate(report, "normal")
        result["finalFormula"] = analyze(report, preview=True)["finalFormula"]
        if mode == "on":
            audit = subprocess.run([sys.executable, str(root / "tests/hrender/validate_rtpm_filtered.py"), str(report), "--small"],
                                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8")
            assert audit.returncode == 0, audit.stdout
            result["nrd"] = json.loads((folder / "filtered-validator.json").read_text(encoding="utf-8"))["nrd"]
        result.update(invocation)
        (folder / "radiance-validator.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        summary["cases"][mode] = result
        (output / (args.prefix + "-summary.json")).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print("RADIANCE_SMALL_PASS", args.configuration, mode, flush=True)
    summary["passed"] = True
    (output / (args.prefix + "-summary.json")).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
