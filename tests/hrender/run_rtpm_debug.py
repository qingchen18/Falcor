"""Targeted final Debug P6 AS and filtered-water proofs; no build/source changes."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

from analyze_capture import analyze
from validate_rtpm import probe, validate


def main():
    root = Path(__file__).resolve().parents[2]
    exe = root / "build/windows-vs2022/bin/Debug/HRenderNew.exe"
    output = root / "build/migration-tests/Debug"
    summary = {"configuration": "Debug", "executableSha256": hashlib.sha256(exe.read_bytes()).hexdigest(), "cases": {}}
    cases = {
        "p6-as-probe-accepted": ["--renderer", "preview", "--clear-only", "--as-probe", "--frames", "2", "--width", "64", "--height", "64"],
        "p6-rtpm-accepted": ["--renderer", "rtpm", "--frames", "12", "--width", "320", "--height", "200", "--photon-count", "65536", "--seed", "1337"],
    }
    for name, flags in cases.items():
        folder = output / name
        folder.mkdir(parents=True, exist_ok=True)
        assert not (folder / "console.log").exists(), "Preserve existing targeted evidence before rerunning"
        report = folder / "result.json"
        command = [str(exe), "--headless", *flags, "--report", str(report), "--capture-dir", str(folder)]
        invocation = {"command": command, "executableSha256": summary["executableSha256"]}
        (folder / "invocation.json").write_text(json.dumps(invocation, indent=2) + "\n", encoding="utf-8")
        print("P6_DEBUG_START", name, flush=True)
        start = time.monotonic()
        with (folder / "console.log").open("w", encoding="utf-8") as log:
            result = subprocess.run(command, cwd=folder, stdout=log, stderr=subprocess.STDOUT, timeout=300)
        invocation.update({"processExitCode": result.returncode, "elapsedSeconds": time.monotonic() - start})
        (folder / "invocation.json").write_text(json.dumps(invocation, indent=2) + "\n", encoding="utf-8")
        assert result.returncode == 0, (name, result.returncode, folder / "console.log")
        if "as-probe" in name:
            audit = probe(report)
        else:
            audit = validate(report, "normal")
            audit["finalFormula"] = analyze(report, preview=True)["finalFormula"]
            check = subprocess.run([sys.executable, str(root / "tests/hrender/validate_rtpm_filtered.py"), str(report), "--small"],
                                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8")
            assert check.returncode == 0, check.stdout
            audit["filtered"] = json.loads((folder / "filtered-validator.json").read_text(encoding="utf-8"))["nrd"]
        audit.update(invocation)
        audit["report"] = str(report)
        (folder / "targeted-validator.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
        summary["cases"][name] = audit
        (output / "p6-targeted-summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print("P6_DEBUG_PASS", name, flush=True)
    summary["passed"] = True
    (output / "p6-targeted-summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
