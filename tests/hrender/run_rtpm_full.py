"""Capture the default P6 three-million-photon desktop render, optionally with NRD."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import time

from analyze_capture import analyze
from validate_rtpm import validate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--configuration", choices=["Debug", "Release"], default="Release")
    parser.add_argument("--prefix", default="p6-rtpm-full-off")
    parser.add_argument("--nrd", action="store_true", help="Run the filtered main pipeline")
    args = parser.parse_args()
    assert args.prefix and all(c.isalnum() or c in "-_" for c in args.prefix)
    root = Path(__file__).resolve().parents[2]
    exe = root / "build/windows-vs2022/bin" / args.configuration / "HRenderNew.exe"
    output = root / "build/migration-tests" / args.configuration / args.prefix
    output.mkdir(parents=True, exist_ok=True)
    report = output / "result.json"
    report.unlink(missing_ok=True)
    command = [str(exe), "--headless", "--renderer", "rtpm", "--frames", "32",
               "--photon-count", "3000000", "--width", "1322", "--height", "1362", "--seed", "1337",
               "--report", str(report), "--capture-dir", str(output)]
    if not args.nrd: command.append("--no-nrd")
    metadata = {"command": command, "executableSha256": hashlib.sha256(exe.read_bytes()).hexdigest()}
    (output / "invocation.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    start = time.monotonic()
    print("P6_FULL_START", str(output), flush=True)
    with (output / "console.log").open("w", encoding="utf-8") as log:
        process = subprocess.run(command, cwd=output, stdout=log, stderr=subprocess.STDOUT, timeout=600)
    metadata.update({"processExitCode": process.returncode, "elapsedSeconds": time.monotonic() - start})
    (output / "invocation.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    assert process.returncode == 0, (process.returncode, output / "console.log")
    assert json.loads(report.read_text(encoding="utf-8"))["denoise"] == args.nrd
    summary = validate(report, "normal")
    summary["denoise"] = args.nrd
    summary["finalShading"] = analyze(report, preview=True)["finalFormula"]
    summary.update(metadata)
    (output / "p6-validator.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
