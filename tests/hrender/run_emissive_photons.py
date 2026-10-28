"""Bounded P4/P6 emissive-only branch checks; never modifies renderer/build files."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import time

import numpy as np
from analyze_capture import analyze, read_captures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--configuration", choices=["Debug", "Release"], default="Release")
    parser.add_argument("--prefix", default="p46-emissive-only")
    parser.add_argument("--renderer", choices=["sspm", "rtpm"], action="append")
    args = parser.parse_args()
    assert args.prefix and all(c.isalnum() or c in "-_" for c in args.prefix)
    root = Path(__file__).resolve().parents[2]
    exe = root / "build/windows-vs2022/bin" / args.configuration / "HRenderNew.exe"
    fixture = root / "tests/hrender/fixtures/PhotonEmissiveOnly.pyscene"
    output = root / "build/migration-tests" / args.configuration
    summary = {"executableSha256": hashlib.sha256(exe.read_bytes()).hexdigest(),
               "fixture": str(fixture), "fixtureSha256": hashlib.sha256(fixture.read_bytes()).hexdigest(), "cases": {}}
    for renderer in ["sspm", "rtpm"]:
        if args.renderer and renderer not in args.renderer: continue
        folder = output / (args.prefix + "-" + renderer)
        folder.mkdir(parents=True, exist_ok=True)
        report = folder / "result.json"
        assert not (folder / "console.log").exists(), "Keep previous evidence; select a fresh --prefix"
        command = [str(exe), "--headless", "--renderer", renderer, "--no-nrd", "--frames", "2",
                   "--photon-count", "65536", "--width", "320", "--height", "200", "--seed", "1337",
                   "--scene", str(fixture), "--report", str(report), "--capture-dir", str(folder)]
        invocation = {"command": command, "executableSha256": summary["executableSha256"], "fixtureSha256": summary["fixtureSha256"]}
        (folder / "invocation.json").write_text(json.dumps(invocation, indent=2) + "\n", encoding="utf-8")
        print("EMISSIVE_START", renderer, flush=True)
        start = time.monotonic()
        with (folder / "console.log").open("w", encoding="utf-8") as log:
            result = subprocess.run(command, cwd=folder, stdout=log, stderr=subprocess.STDOUT, timeout=240)
        invocation.update({"processExitCode": result.returncode, "elapsedSeconds": time.monotonic() - start})
        (folder / "invocation.json").write_text(json.dumps(invocation, indent=2) + "\n", encoding="utf-8")
        assert result.returncode == 0, (renderer, result.returncode, folder / "console.log")
        data, images = read_captures(report)
        assert data["success"] and not data["denoise"] and data["frames"] == 2
        assert data["scene"] == fixture.as_posix()
        stats = data[renderer]
        if renderer == "sspm":
            assert stats["analyticPhotons"] == 0, "Analytic emitter contaminated the mesh-light test"
            assert stats["emissivePhotons"] > 0 and stats["launchedPhotons"] > 0
            assert stats["globalHits"] > 0 and stats["screenDeposits"] > 0, "Emissive photons did not reach receivers"
        else:
            assert data.get("composition") == {"mode": "radiance", "fluxSource": "gPhotonImage"}
            assert stats["valid"] and not stats["overflow"] and not any(stats["dropped"])
            assert stats["emittedPhotons"] == 65536 and not stats["noLights"]
            assert stats["counts"][1] > 0 and stats["counts"][0] == 0, "Expected diffuse-only global photons"
            assert stats["generationCount"] == stats["asBuildCount"]
        raw = images["gSpecularRadianceHitDist"][..., :3]
        final = images["finalOutput"][..., :3]
        assert np.any(raw > 0) and np.any(final > 0), "No observable emissive photon transport"
        audit = analyze(report, preview=True)
        case = {"passed": True, "statistics": stats, "report": str(report),
                "rawRadianceSum": float(raw.sum()), "finalRadianceSum": float(final.sum()),
                "finalFormula": audit["finalFormula"], **invocation}
        (folder / "emissive-validator.json").write_text(json.dumps(case, indent=2) + "\n", encoding="utf-8")
        summary["cases"][renderer] = case
        (output / (args.prefix + "-summary.json")).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print("EMISSIVE_PASS", renderer, stats, flush=True)
    summary["passed"] = True
    (output / (args.prefix + "-summary.json")).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
